"""Isolate the effect of labeled activation identities on a fixed periodic predictor."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from error_calibration import queries
from fixed_scale import at_scale, fit_scales
from key_value_audit import slots
from phase_shift import harmonics, measure
from periodic_kernel import OFFSETS
from rank_evidence import replay_bound, table_at
from transformer_transfer import D, TEST_MODULI, train_target

ROOTS=(9127,9829)
BASE_RIDGE=.30
REFERENCE_N=9
FIXED_DOSE=.5
MIN_FIT=6


def partition(p,seed):
    rng=np.random.default_rng(3600000+seed)
    hold_n=7 if p==23 else 8
    for _ in range(100):
        fit,held=np.split(rng.permutation(p),[p-hold_n])
        qs=queries(held,OFFSETS,p,0)
        if qs.shape[1]>=4*p:
            return fit,held
    raise RuntimeError("identity geometry produced too few held queries")


def ridge(features, table, fit):
    phi=features-features[fit].mean(0)
    center=table[fit].mean(0)
    x=phi[fit]
    # Hold the per-example objective fixed at all sample sizes.
    ridge_weight=BASE_RIDGE*len(fit)/REFERENCE_N
    weights=np.linalg.solve(x.T@x+ridge_weight*np.eye(x.shape[1]),x.T@(table[fit]-center))
    return phi@weights+center


def distance(y,target,p):
    a=(y.argmax(1)-target)%p
    return np.minimum(a,p-a)


@torch.no_grad()
def audit_position(model,p,sums,logits,acts,fit,held,pos):
    res,q,k,v=acts
    table=table_at(k,v,p,pos)
    origin,donor,old,new,shift=queries(held,OFFSETS,p,pos)
    assert np.isin(old,held).all() and np.isin(new,held).all()
    features=np.column_stack([harmonics(np.arange(p),h,p) for h in range(1,9)])
    # Same six activation identities provide a magnitude reference for every budget.
    refs=fit_scales(table,fit[:MIN_FIT],p)
    shared_norm=np.asarray([refs[int(d)][0] for d in shift])*FIXED_DOSE
    base=replay_bound(model,res,q,k,v,pos,origin,None)
    actual=table[new]-table[old]
    full=replay_bound(model,res,q,k,v,pos,origin,actual)
    assert np.allclose(base,logits[origin],atol=.002,rtol=.0003)
    assert np.allclose(full,logits[donor],atol=.002,rtol=.0003)
    target=sums[donor]
    initial=sums[origin]
    opposite=(initial-shift)%p
    loss0=distance(base,target,p)
    def score(y):
        diff=distance(y,target,p)-loss0
        return {**measure(y,target,opposite,initial,p),"improved":int(sum(diff<0)),"harmed":int(sum(diff>0))}
    truth=actual.reshape(-1,2,D)
    un=np.linalg.norm(truth,axis=2)
    rows={}
    for n in sorted(set((6,9,12,16,len(fit)))):
        pred=ridge(features,table,fit[:n])
        edit=pred[new]-pred[old]
        v0=edit.reshape(-1,2,D)
        dn=np.linalg.norm(v0,axis=2)
        p0=dn*un
        cos=np.divide((v0*truth).sum(2),p0,out=np.zeros_like(p0),where=p0>1e-10)
        err=np.square(v0-truth).sum(2)
        rows[str(n)]={"native":score(replay_bound(model,res,q,k,v,pos,origin,edit)),
                      "fixed":score(replay_bound(model,res,q,k,v,pos,origin,at_scale(edit,shared_norm))),
                      "donor_delta_error_sq":err.sum(0).tolist(),
                      "donor_delta_energy_sq":np.square(un).sum(0).tolist(),
                      "cos_sum":cos.sum(0).tolist(),"cos_count":(p0>1e-10).sum(0).tolist(),
                      "norm_sum":dn.sum(0).tolist()}
    return {"base":score(base),"full_donor":score(full),
            "fixed_donor":score(replay_bound(model,res,q,k,v,pos,origin,at_scale(actual,shared_norm))),
            "fallback_offsets":sum(n<3 for _,n in refs.values()),
            "replay_error":float(np.abs(full-logits[donor]).max()),"budgets":rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=ROOTS,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    targets=[]
    for j,p in enumerate(TEST_MODULI):
        for i in range(3):
            seed=args.seed+215000+100*j+i
            print("Target",p,seed,flush=True)
            model,_,sums,logits,steps=train_target(p,seed)
            _,*acts=slots(model,p)
            fit,held=partition(p,seed)
            pos={str(s):audit_position(model,p,sums,logits,acts,fit,held,s) for s in (0,1)}
            targets.append({"modulus":p,"seed":seed,"grid_accuracy":float(np.mean(logits.argmax(1)==sums)),
                            "steps":steps,"fit_order":fit.tolist(),"held":held.tolist(),"positions":pos})
    sources=("activation_budget.py","rank_evidence.py","error_calibration.py","fixed_scale.py",
             "periodic_kernel.py","key_value_audit.py","phase_shift.py","transformer_transfer.py",
             "calibration_sweep.py","blinded.py")
    run={"protocol":"activation-budget-v0.15","root_seed":args.seed,"targets":targets,
         "runtime":{"cpu":True,"colab":"COLAB_RELEASE_TAG" in os.environ,
                    "numpy":np.__version__,"torch":str(torch.__version__),
                    "sha256":{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in sources}}}
    args.output.write_text(json.dumps(run,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
