"""Use calibration-only intervention outcomes to choose a dose or abstain."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from fixed_scale import at_scale, fit_scales
from key_value_audit import slots
from periodic_kernel import EXTRA, OFFSETS, select_curves
from phase_shift import measure
from transformer_transfer import D, TEST_MODULI, train_target

ROOTS = (2713, 3181)
ACTIONS = ("zero", "dose_00625", "dose_0125", "dose_025", "dose_050", "dose_100", "native")
SCALES = (0.0625, 0.125, 0.25, 0.50, 1.0)
RIDGE = 1.0
ABSTAIN_MARGIN = 0.25


def queries(identities, offsets, p, pos):
    allowed = set(identities.tolist())
    rows = []
    for old in identities:
        for d in offsets:
            new = (old+d) % p
            if new not in allowed:
                continue
            for other in range(p):
                base, donor = ((old*p+other,new*p+other) if pos==0
                               else (other*p+old,other*p+new))
                rows.append((base,donor,old,new,d))
    return np.asarray(rows,dtype=np.int64).reshape(-1,5).T


def split(p, seed, pos):
    # Calibration endpoints must support several transitions; screen identity geometry only.
    rng = np.random.default_rng(1000000 + 2*seed + pos)
    for attempt in range(1,101):
        fit, cal, hold = np.split(rng.permutation(p),[p//2,3*p//4])
        if (queries(cal,OFFSETS,p,pos).shape[1]>=6*p
                and queries(hold,OFFSETS,p,pos).shape[1]>=4*p
                and queries(hold,EXTRA,p,pos).shape[1]>=2*p):
            return fit,cal,hold,attempt
    raise RuntimeError("identity-only split search failed")


def circular(y, target, p):
    d=(y-target)%p
    return np.minimum(d,p-d)


def gap(y):
    two = np.partition(y,-2,axis=1)[:,-2:]
    return two[:,1]-two[:,0]


def features(before, after, att0, att1, shift, p):
    # Discard label identities. These features cannot compare an output class to a requested label.
    delta=after-before
    delta-=delta.mean(axis=1,keepdims=True)
    return np.column_stack((np.log1p(gap(before)),np.log1p(gap(after)),
                            np.log1p(np.sqrt(np.square(delta).mean(axis=1))),
                            np.abs(att1-att0).mean(axis=(1,2)),np.abs(shift)/p))


def ridge_risks(cal_x, test_x, improvement):
    # Per-action regularized linear score with intercept. Fixed regularization, no held tuning.
    mu=cal_x.mean(axis=0)
    sigma=np.maximum(cal_x.std(axis=0),1e-6)
    fitted=np.clip((cal_x-mu)/sigma,-5,5)
    test=np.clip((test_x-mu)/sigma,-5,5)
    center=improvement.mean()
    gram=fitted.T@fitted/len(fitted)+RIDGE*np.eye(fitted.shape[1])
    w=np.linalg.solve(gram,fitted.T@(improvement-center)/len(fitted))
    return center+test@w


@torch.no_grad()
def audit(model,p,logits,sums,acts,seed,pos):
    residual,q,k,v=acts
    fit,cal,hold,attempt=split(p,seed,pos)
    row_cal=queries(cal,OFFSETS,p,pos)
    row_test=queries(hold,OFFSETS+EXTRA,p,pos)
    center_index=np.arange(p)*(p if pos==0 else 1)
    table=np.concatenate([x[center_index,pos].reshape(p,D).numpy() for x in (k,v)],axis=1).astype(np.float64)
    centered=table-table[fit].mean(axis=0)
    norm=np.repeat(np.sqrt(np.square(centered[fit].reshape(-1,2,D)).mean(axis=(0,2))),D)
    (fourier,_),(kernel,_)=select_curves(centered/norm,fit,cal,p)
    fit_dose=fit_scales(table,fit,p)

    def candidate(rows,curve):
        origin,donor,old,new,step=rows
        k0,v0=k[origin],v[origin]
        d=(curve[new]-curve[old])*norm
        reference=np.asarray([fit_dose[int(s)][0] for s in step])
        direction=at_scale(d,reference)
        def run(edit):
            kk,vv=k0.clone(),v0.clone()
            if edit is not None:
                ek,ev=np.split(edit,2,axis=1)
                kk[:,pos]+=torch.as_tensor(ek,dtype=k.dtype).reshape(-1,2,D//2)
                vv[:,pos]+=torch.as_tensor(ev,dtype=v.dtype).reshape(-1,2,D//2)
            w=torch.softmax(torch.einsum("nhd,nshd->nsh",q[origin],kk)/(D//2)**0.5,dim=1)
            c=torch.einsum("nsh,nshd->nhd",w,vv).reshape(-1,D)
            return model.decode(residual[origin]+model.attention.out_proj(c)).numpy(),w.numpy()
        base,att0=run(None)
        assert np.allclose(base,logits[origin],rtol=.0003,atol=.002)
        candidates=[base]
        predictors=[]
        for edit in [a*direction for a in SCALES]+[d]:
            out,att1=run(edit)
            predictors.append(features(base,out,att0,att1,step,p))
            candidates.append(out)
        return np.stack(candidates,axis=1),predictors

    result={}
    initial,target=sums[row_test[0]],sums[row_test[1]]
    step=row_test[-1]
    reverse=(initial-step)%p
    rr=np.arange(len(step))
    for name,curve in (("fourier",fourier),("kernel",kernel)):
        cy,cx=candidate(row_cal,curve)
        ty,tx=candidate(row_test,curve)
        loss=circular(cy.argmax(2),sums[row_cal[1]][:,None],p)
        delta=loss[:,[0]]-loss
        global_action=int(np.argmax(delta.mean(axis=0)))
        expected=np.column_stack([np.full(len(step),ABSTAIN_MARGIN)]+
                 [ridge_risks(x,z,delta[:,j]) for j,(x,z) in enumerate(zip(cx,tx),1)])
        gate=expected.argmax(axis=1)
        test_delta=circular(ty[:,0].argmax(1),target,p)
        acts={"global_calibrated":np.full(len(step),global_action,dtype=int),"ridge_gate":gate}
        per={k:ty[:,i] for i,k in enumerate(ACTIONS)}
        per.update({k:ty[rr,a] for k,a in acts.items()})
        # Optimistic menu ceiling only, uses held labels and is never part of the policy.
        oracle=circular(ty.argmax(2),target[:,None],p).argmin(axis=1)
        per["held_oracle_menu"]=ty[rr,oracle]
        sub={}
        for g,mask in (("primary",np.isin(step,OFFSETS)),("extra_offsets",np.isin(step,EXTRA))):
            measures={}
            for arm,y in per.items():
                m=measure(y[mask],target[mask],reverse[mask],initial[mask],p)
                change=circular(y.argmax(1),target,p)-test_delta
                m.update({"improved":int(sum(change[mask]<0)),"worsened":int(sum(change[mask]>0))})
                if arm in acts:
                    m["applied"]=int(sum(acts[arm][mask]>0))
                measures[arm]=m
            sub[g]=measures
        result[name]={"global_action":ACTIONS[global_action],"cal_queries":len(cy),
                      "cal_mean_error":[float(x) for x in loss.mean(axis=0)],
                      "metrics":sub}
    return {"fit":fit.tolist(),"cal":cal.tolist(),"held":hold.tolist(),"split_attempt":attempt,"methods":result}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=ROOTS)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    targets=[]
    for j,mod in enumerate(TEST_MODULI):
        for t in range(3):
            seed=a.seed+120000+100*j+t
            print("Target",mod,seed,flush=True)
            model,_,sums,logits,steps=train_target(mod,seed)
            _,*acts=slots(model,mod)
            targets.append({"modulus":mod,"seed":seed,"grid_accuracy":float(np.mean(logits.argmax(1)==sums)),
                            "training_steps":steps,"positions":{str(i):audit(model,mod,logits,sums,acts,seed,i) for i in (0,1)}})
    files=("error_calibration.py","fixed_scale.py","periodic_kernel.py","key_value_audit.py",
           "phase_shift.py","transformer_transfer.py","calibration_sweep.py","blinded.py")
    run={"protocol":"error-calibration-v0.11","root_seed":a.seed,"targets":targets,
         "runtime":{"cpu":True,"colab":"COLAB_RELEASE_TAG" in os.environ,
                    "torch":str(torch.__version__),"numpy":np.__version__,
                    "sha256":{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in files}}}
    a.output.write_text(json.dumps(run,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
