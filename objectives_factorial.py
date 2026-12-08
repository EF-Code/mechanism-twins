"""Compare intervention losses, then cross data, features, and loss on fresh targets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy, normalize, softmax
from activation_budget import distance, ridge
from error_calibration import queries
from fixed_scale import fit_scales
from input_features import maps
from key_value_audit import slots
from periodic_kernel import OFFSETS
from phase_shift import measure
from rank_evidence import table_at
from transformer_transfer import D, TEST_MODULI, train_target

ROOTS=(12101,12839)
FIT_DOSE=.25
DOSES=(0.,.0625,.125,.25,.50,1.)
STEPS=72
BATCH=128


def split(p,seed):
    rng=np.random.default_rng(4380000+seed)
    for _ in range(300):
        fit,val,held=np.split(rng.permutation(p),[16,20 if p==23 else 22])
        if all(queries(xs,OFFSETS,p,0).shape[1]>=minimum*p
               for xs,minimum in ((fit[:6],4),(val,2),(held,2))):
            return fit,val,held
    raise RuntimeError("no eligible identity partition")


def fit_position(model,p,seed,pos,sums,logits,acts,fit,val,hold,phase):
    res,q,k,v=acts
    table=table_at(k,v,p,pos)
    magnitude=fit_scales(table,fit[:6],p)
    fmaps=maps(p,seed)
    def t(x):
        return torch.as_tensor(x,dtype=torch.float32)
    def make(ids,features):
        o,d,old,new,shift=queries(ids,OFFSETS,p,pos)
        phi=t(features[new]-features[old])
        norm=t(np.asarray([magnitude[int(a)][0] for a in shift]))
        return o,d,old,new,shift,phi,norm
    def replay(o,delta=None,donor=None):
        kk,vv=k[o].clone(),v[o].clone()
        if donor is not None:
            kk[:,pos],vv[:,pos]=k[donor,pos],v[donor,pos]
        elif delta is not None:
            slot=(torch.arange(3)==pos)[None,:,None,None]
            kk=kk+slot*delta[:,0].reshape(-1,1,2,D//2)
            vv=vv+slot*delta[:,1].reshape(-1,1,2,D//2)
        w=softmax(torch.einsum("nhd,nshd->nsh",q[o],kk)/(D//2)**.5,dim=1)
        c=torch.einsum("nsh,nshd->nhd",w,vv).reshape(-1,D)
        return model.decode(res[o]+model.attention.out_proj(c))
    def unit(delta):
        return normalize(delta.reshape(-1,2,D),dim=2,eps=1e-10)
    o,d,old,new,shift,_,norm=make(hold,fmaps["fourier_low"])
    base=replay(o).numpy()
    full=replay(o,donor=d).numpy()
    target=sums[d]
    init=sums[o]
    reverse=(init-shift)%p
    loss0=distance(base,target,p)
    assert np.allclose(base,logits[o],atol=.002,rtol=.0003)
    assert np.allclose(full,logits[d],atol=.002,rtol=.0003)
    def score(z,dose):
        error=distance(z,target,p)
        diff=error-loss0
        return {**measure(z,target,reverse,init,p),"improved":int(sum(diff<0)),
                "harmed":int(sum(diff>0)),"edited":len(o) if dose else 0}
    controls={"no_edit":score(base,0),"full_donor":score(full,1),
              "fixed_donor":score(replay(o,unit(t(table[new]-table[old]))*norm[:,:,None]*FIT_DOSE).numpy(),FIT_DOSE)}
    arms={}
    combinations=[(16,"circular_anchors")] if phase=="objective" else [
        (n,m) for n in (6,16) for m in ("fourier_low","circular_anchors")]
    for n,m in combinations:
        feature=fmaps[m]
        evidence=fit[:n]
        f,dd,a,b,_,xf,sf=make(evidence,feature)
        vf,vd,_,_,_,xv,sv=make(val,feature)
        _,_,_,_,_,xt,st=make(hold,feature)
        truth=unit(t(table[b]-table[a]))
        yf=torch.as_tensor(sums[dd])
        arc=(torch.arange(p)[None,:]-yf[:,None])%p
        cost=torch.minimum(arc,p-arc).float()/(p//2)
        # Recompute the same closed-form coefficients used by activation ridge.
        z=feature-feature[evidence].mean(0)
        x=z[evidence]
        y=table[evidence]-table[evidence].mean(0)
        w0=t(np.linalg.solve(x.T@x+(.30*n/9)*np.eye(x.shape[1]),x.T@y))
        assert np.allclose((z@w0.numpy())+table[evidence].mean(0),ridge(feature,table,evidence),atol=1e-5)
        weights={"ridge":w0}
        losses={}
        for how in ("angular","circular","mixed"):
            w=w0.clone().requires_grad_(True)
            opt=torch.optim.Adam([w],lr=.012)
            rng=np.random.default_rng(4590000+seed+pos)
            tracked=[]
            for _ in range(STEPS):
                ids=rng.choice(len(f),min(len(f),BATCH),replace=False)
                u=unit(xf[ids]@w)
                ang=(1-(u*truth[ids]).sum(2)).mean()
                reg=.001*(w-w0).square().mean()
                if how=="angular":
                    loss=ang+reg
                else:
                    pred=replay(f[ids],u*sf[ids,:,None]*FIT_DOSE)
                    risk=(softmax(pred/2,dim=1)*cost[ids]).sum(1).mean()
                    loss=risk+.1*cross_entropy(pred,yf[ids])+reg
                    if how=="mixed":
                        loss=loss+.25*ang
                opt.zero_grad()
                loss.backward()
                opt.step()
                tracked.append(float(loss.detach()))
            weights[how]=w.detach()
            losses[how]=[float(np.mean(tracked[:8])),float(np.mean(tracked[-8:]))]
        with torch.no_grad():
            for how,w in weights.items():
                ut,uv=unit(xt@w),unit(xv@w)
                assert float((ut.norm(dim=2)-1).abs().max())<1e-5
                ddose=[float(distance(replay(vf,uv*sv[:,:,None]*dose).numpy(),sums[vd],p).mean()) for dose in DOSES]
                best=DOSES[int(np.argmin(ddose))]
                key=f"{n}:{m}:{how}"
                donor_unit=unit(t(table[new]-table[old]))
                arms[key]={"train_loss":losses.get(how),"dose":best,"tune_error":ddose,
                           "donor_cos_sum":(ut*donor_unit).sum(2).sum(0).tolist(),
                           "fixed":score(replay(o,ut*st[:,:,None]*FIT_DOSE).numpy(),FIT_DOSE),
                           "tuned":score(replay(o,ut*st[:,:,None]*best).numpy(),best)}
    return {"controls":controls,"arms":arms,"replay_error":float(np.abs(full-logits[d]).max())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=ROOTS,required=True)
    p.add_argument("--phase",choices=("objective","factorial"),required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    targets=[]
    phase_offset=250000 if a.phase=="objective" else 275000
    for j,mod in enumerate(TEST_MODULI):
        for i in range(3 if a.phase=="objective" else 2):
            seed=a.seed+phase_offset+100*j+i
            print("Target",a.phase,mod,seed,flush=True)
            model,_,sums,logits,steps=train_target(mod,seed)
            model.requires_grad_(False)
            _,*acts=slots(model,mod)
            fit,val,held=split(mod,seed)
            pos={str(s):fit_position(model,mod,seed,s,sums,logits,acts,fit,val,held,a.phase) for s in (0,1)}
            targets.append({"modulus":mod,"seed":seed,"fit":fit.tolist(),"tune":val.tolist(),"held":held.tolist(),
                            "accuracy":float(np.mean(logits.argmax(1)==sums)),"steps":steps,"positions":pos})
    names=("objectives_factorial.py","input_features.py","activation_budget.py","rank_evidence.py","error_calibration.py",
           "fixed_scale.py","periodic_kernel.py","key_value_audit.py","phase_shift.py","transformer_transfer.py",
           "calibration_sweep.py","blinded.py")
    run={"protocol":"objective-factorial-v0.17","phase":a.phase,"root_seed":a.seed,"targets":targets,
         "runtime":{"cpu":True,"colab":"COLAB_RELEASE_TAG" in os.environ,"torch":str(torch.__version__),
                    "numpy":np.__version__,"sha256":{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                                     for f in names}}}
    a.output.write_text(json.dumps(run,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
