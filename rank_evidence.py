"""Separate rank and prediction limits for held-identity key/value edits."""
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
from periodic_kernel import OFFSETS
from phase_shift import harmonics, measure
from transformer_transfer import D, TEST_MODULI, train_target

ROOTS = (7307, 8111)
RANKS = (4, 8, 16, 2*D)
LAMBDAS = (.001,.03,.3,3.)
FIXED_DOSE = .5


def partition(p,seed):
    rng=np.random.default_rng(3100000+seed)
    for _ in range(100):
        fit,tune,hold=np.split(rng.permutation(p),[p//2+1,3*p//4])
        if queries(hold,OFFSETS,p,0).shape[1]>=4*p:
            return fit,tune,hold
    raise RuntimeError("empty probe split")


def table_at(k,v,p,pos):
    indices=np.arange(p)*(p if pos==0 else 1)
    return np.concatenate([x[indices,pos].reshape(p,D).numpy() for x in (k,v)],axis=1).astype(np.float64)


def predict_in_space(z, frame, features, fit, tune):
    x=features-features[fit].mean(0)
    a=x[fit]
    b=z[fit]@frame
    best=None
    for l in LAMBDAS:
        w=np.linalg.solve(a.T@a+l*np.eye(a.shape[1]),a.T@b)
        pred=(x@w)@frame.T
        val=float(np.square(pred[tune]-z[tune]).mean())
        if best is None or val<best[0]:
            best=(val,l,pred)
    return best


@torch.no_grad()
def audit(p,seed):
    with torch.enable_grad():
        model,_,sums,logits,steps=train_target(p,seed)
    _,res,q,k,v=slots(model,p)
    fitmax,tune,hold=partition(p,seed)
    tables=[table_at(k,v,p,i) for i in (0,1)]
    harmonic=np.column_stack([harmonics(np.arange(p),j,p) for j in range(1,9)])
    rows={pos:queries(hold,OFFSETS,p,pos) for pos in (0,1)}
    observed={}
    controls={}
    for pos,(origin,donor,old,new,shift) in rows.items():
        initial,target=sums[origin],sums[donor]
        reverse=(initial-shift)%p

        def score(delta, pos=pos, origin=origin, target=target, reverse=reverse, initial=initial):
            y=replay_bound(model,res,q,k,v,pos,origin,delta)
            return measure(y,target,reverse,initial,p)

        raw=tables[pos][new]-tables[pos][old]
        base,full=(replay_bound(model,res,q,k,v,pos,origin,delta) for delta in (None,raw))
        assert np.allclose(base,logits[origin],rtol=.0003,atol=.002)
        assert np.allclose(full,logits[donor],rtol=.0003,atol=.002)
        observed[pos]=(old,new,shift,raw,score)
        controls[str(pos)]={"no_edit":score(None),"full_replay":score(raw),
                            "replay_error":float(np.abs(full-logits[donor]).max())}

    levels={}
    for fit in (fitmax[:9],fitmax):
        centered=[t-t[fit].mean(0) for t in tables]
        scales=[np.repeat(np.sqrt(np.square(c[fit].reshape(-1,2,D)).mean(axis=(0,2))),D) for c in centered]
        zs=[c/s for c,s in zip(centered,scales)]
        _,singular,vt=np.linalg.svd(np.concatenate([z[fit] for z in zs]),full_matrices=False)
        assert singular[15] > 1e-9
        refs=[fit_scales(table,fit,p) for table in tables]
        by_rank={}
        for rank in RANKS:
            frame=np.eye(2*D) if rank==2*D else vt[:rank].T
            pos_rows={}
            for pos in (0,1):
                old,new,shift,raw,score=observed[pos]
                scale=scales[pos]
                reference=np.asarray([refs[pos][int(d)][0] for d in shift])*FIXED_DOSE
                standardized=raw/scale
                oracle=((standardized@frame)@frame.T)*scale
                val,l,pred=predict_in_space(zs[pos],frame,harmonic,fit,tune)
                estimated=(pred[new]-pred[old])*scale
                if rank==2*D:
                    assert np.array_equal(oracle,raw) or np.allclose(oracle,raw,atol=1e-12)
                mag=lambda a:np.linalg.norm(a.reshape(-1,2,D),axis=2).mean(0).tolist()
                orafix,predfix=at_scale(oracle,reference),at_scale(estimated,reference)
                pos_rows[str(pos)]={"lambda":l,"tuning_mse":val,"native_norms":{"donor":mag(oracle),"predictor":mag(estimated)},
                     "fixed_norms":{"donor":mag(orafix),"predictor":mag(predfix)},
                     "standardized_retained_energy":float(np.square(oracle/scale).sum()/np.square(standardized).sum()),
                     "metrics":{"donor_native":score(oracle),"fit_native":score(estimated),
                                "donor_fixed":score(orafix),"fit_fixed":score(predfix)}}
            by_rank[str(rank)]=pos_rows
        levels[str(len(fit))]={"fit":fit.tolist(),"ranks":by_rank}
    return {"modulus":p,"seed":seed,"grid_accuracy":float(np.mean(logits.argmax(1)==sums)),
            "steps":steps,"tune":tune.tolist(),"held":hold.tolist(),"controls":controls,"budgets":levels}


def replay_bound(model,res,q,k,v,pos,origin,delta):
    kk,vv=k[origin].clone(),v[origin].clone()
    if delta is not None:
        a,b=np.split(delta,2,axis=1)
        kk[:,pos]+=torch.as_tensor(a,dtype=k.dtype).reshape(-1,2,D//2)
        vv[:,pos]+=torch.as_tensor(b,dtype=v.dtype).reshape(-1,2,D//2)
    w=torch.softmax(torch.einsum("nhd,nshd->nsh",q[origin],kk)/(D//2)**.5,dim=1)
    h=torch.einsum("nsh,nshd->nhd",w,vv).reshape(-1,D)
    return model.decode(res[origin]+model.attention.out_proj(h)).numpy()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed",type=int,choices=ROOTS,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(1)
    targets=[]
    for j,p in enumerate(TEST_MODULI):
        for i in range(3):
            seed=args.seed+190000+100*j+i
            print("Target",p,seed,flush=True)
            targets.append(audit(p,seed))
    names=("rank_evidence.py","error_calibration.py","fixed_scale.py","periodic_kernel.py","key_value_audit.py",
           "phase_shift.py","transformer_transfer.py","calibration_sweep.py","blinded.py")
    run={"protocol":"rank-evidence-v0.14","root_seed":args.seed,"rank_levels":RANKS,"targets":targets,
         "runtime":{"cpu":True,"colab":"COLAB_RELEASE_TAG" in os.environ,"torch":str(torch.__version__),
                    "numpy":np.__version__,"sha256":{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                                     for f in names}}}
    args.output.write_text(json.dumps(run,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
