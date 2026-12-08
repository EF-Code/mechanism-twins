"""Test whether recipient context improves equal-rank counterfactual edit directions."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy, normalize, softmax

from error_calibration import queries, split
from fixed_scale import fit_scales
from key_value_audit import slots
from periodic_kernel import OFFSETS, select_curves
from phase_shift import harmonics, measure
from transformer_transfer import D, TEST_MODULI, train_target

ROOTS = (5501, 6211)
DOSES = (0., .0625, .125, .25, .50, 1.)
FIT_DOSE = .50
STEPS = 140
BATCH = 192


def tensor(a):
    return torch.as_tensor(a,dtype=torch.float32)


def blocks(k,v,p,pos):
    ix=np.arange(p)*(p if pos==0 else 1)
    return np.concatenate([a[ix,pos].reshape(p,D).numpy() for a in (k,v)],axis=1).astype(np.float64)


def context_gains(table,fit):
    centered=table-table[fit].mean(0)
    scale=np.repeat(np.sqrt(np.square(centered[fit].reshape(-1,2,D)).mean(axis=(0,2))),D)
    z=centered/scale
    _,_,vt=np.linalg.svd(z[fit],full_matrices=False)
    axes=vt[:4].copy()
    # Remove arbitrary sign flips across SVD implementations.
    sign=np.sign(axes[np.arange(4),np.abs(axes).argmax(axis=1)])
    scores=z@(axes*sign[:,None]).T
    return 1+.75*np.tanh(scores/np.maximum(scores[fit].std(0),1e-8))


def fit_trial(model,p,sums,logits,acts,seed,pos):
    res,q,k,v=acts
    fit,tune,held,_=split(p,seed,pos)
    cfit,ctune,cheld=np.split(np.random.default_rng(2420000+2*seed+pos).permutation(p),[p//2,3*p//4])
    table=blocks(k,v,p,pos)
    center=table-table[fit].mean(0)
    std=np.repeat(np.sqrt(np.square(center[fit].reshape(-1,2,D)).mean(axis=(0,2))),D)
    (_,choice),_=select_curves(center/std,fit,tune,p)
    x=np.column_stack([harmonics(np.arange(p),f,p) for f in choice["config"]])
    x -= x[fit].mean(0)
    w0=tensor(np.linalg.lstsq(x[fit],center[fit]/std,rcond=None)[0])
    std_t=tensor(std)
    ref=fit_scales(table,fit,p)
    gains=context_gains(blocks(k,v,p,1-pos),cfit)

    def make(ids,context,group):
        base,donor,old,new,shift=queries(ids,OFFSETS,p,pos)
        other=base%p if pos==0 else base//p
        kept=np.flatnonzero(np.isin(other,context))
        base,donor,old,new,shift,other=(a[kept] for a in (base,donor,old,new,shift,other))
        pairs=np.column_stack((old,new,shift))
        rng=np.random.default_rng(2610000+seed+19*pos+719*group)
        # Shuffle within edited transition and context split: each arm sees the same marginal inputs.
        shuffled_other=other.copy()
        for pair in np.unique(pairs,axis=0):
            ix=np.flatnonzero((pairs==pair).all(axis=1))
            order=rng.permutation(len(ix))
            # Derange: every probe receives different context, retaining the exact group multiset.
            shuffled_other[ix[order]]=other[ix[np.roll(order,1)]]
        assert (shuffled_other!=other).all()
        phi=x[new]-x[old]
        feats={"shared":tensor(phi),"context":tensor(phi*gains[other]),
               "shuffled":tensor(phi*gains[shuffled_other])}
        return base,donor,shift,feats,tensor(np.asarray([ref[int(d)][0] for d in shift]))

    train=make(fit,cfit,0)
    validation=make(tune,ctune,1)
    double=make(held,cheld,2)
    familiar=make(held,cfit,3)
    origin,donor,_,xf,sf=train
    y=torch.as_tensor(sums[donor])
    distance=(torch.arange(p)[None,:]-y[:,None])%p
    costs=torch.minimum(distance,p-distance).float()/(p//2)

    def edit(features,w):
        return normalize(((features@w)*std_t).reshape(-1,2,D),dim=2,eps=1e-10)

    def replay(base,delta=None,donor=None):
        kk,vv=k[base].clone(),v[base].clone()
        if donor is not None:
            kk[:,pos],vv[:,pos]=k[donor,pos],v[donor,pos]
        elif delta is not None:
            slot=(torch.arange(3)==pos)[None,:,None,None]
            kk=kk+slot*delta[:,0].reshape(-1,1,2,D//2)
            vv=vv+slot*delta[:,1].reshape(-1,1,2,D//2)
        a=softmax(torch.einsum("nhd,nshd->nsh",q[base],kk)/(D//2)**.5,dim=1)
        c=torch.einsum("nsh,nshd->nhd",a,vv).reshape(-1,D)
        return model.decode(res[base]+model.attention.out_proj(c))

    weights={"activation_ls":w0}
    train_losses={}
    for name in ("shared","context","shuffled"):
        w=w0.clone().requires_grad_(True)
        opt=torch.optim.Adam([w],lr=.012)
        rng=np.random.default_rng(2810000+seed+pos)
        losses=[]
        for _ in range(STEPS):
            i=rng.choice(len(origin),min(BATCH,len(origin)),replace=False)
            z=replay(origin[i],edit(xf[name][i],w)*sf[i,:,None]*FIT_DOSE)
            risk=(softmax(z,dim=1)*costs[i]).sum(1).mean()
            loss=risk+.15*cross_entropy(z,y[i])+.01*(w-w0).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        weights[name]=w.detach()
        train_losses[name]=[float(np.mean(losses[:10])),float(np.mean(losses[-10:]))]

    def dist(y,target):
        d=(y.argmax(1)-target)%p
        return np.minimum(d,p-d)

    @torch.no_grad()
    def evaluate():
        orient=lambda n: "shared" if n=="activation_ls" else n
        o,don,_,features,size=validation
        tuning={}
        for name,w in weights.items():
            u=edit(features[orient(name)],w)*size[:,:,None]
            losses=[float(dist(replay(o,delta=u*d).numpy(),sums[don]).mean()) for d in DOSES]
            tuning[name]={"chosen_dose":DOSES[int(np.argmin(losses))],"validation_errors":losses}
        output={}
        for name,rows in (("double_held",double),("familiar_context",familiar)):
            o,don,shift,features,size=rows
            target=sums[don]
            clean=replay(o).numpy()
            full=replay(o,donor=don).numpy()
            assert np.allclose(clean,logits[o],rtol=.0003,atol=.002)
            assert np.allclose(full,logits[don],rtol=.0003,atol=.002)
            before=dist(clean,target)
            labels=sums[o]
            def score(y,dose):
                m=measure(y,target,(labels-shift)%p,labels,p)
                change=dist(y,target)-before
                return {**m,"improved":int(sum(change<0)),"harmed":int(sum(change>0)),
                        "edited":len(target) if dose else 0}
            scores={"unchanged":score(clean,0),"full_replay":score(full,1)}
            for method,w in weights.items():
                unit=edit(features[orient(method)],w)
                assert float((unit.norm(dim=2)-1).abs().max())<1e-5
                for tag,dose in (("fixed",FIT_DOSE),("tuned",tuning[method]["chosen_dose"])):
                    scores[method+"_"+tag]=score(replay(o,unit*size[:,:,None]*dose).numpy(),dose)
            wrong=edit(features["shuffled"],weights["context"])*size[:,:,None]*FIT_DOSE
            scores["context_scrambled_test_fixed"]=score(replay(o,wrong).numpy(),FIT_DOSE)
            output[name]=scores
        return tuning,output

    tuning,metrics=evaluate()
    return {"edited_identities":{"fit":fit.tolist(),"tune":tune.tolist(),"held":held.tolist()},
            "context_identities":{"fit":cfit.tolist(),"tune":ctune.tolist(),"held":cheld.tolist()},
            "frequencies":choice["config"],"parameters_per_trained_arm":int(w0.numel()),
            "fit_probes":len(train[0]),"tune_probes":len(validation[0]),"train_losses":train_losses,
            "tuning":tuning,"metrics":metrics}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed",type=int,choices=ROOTS,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(1)
    targets=[]
    for j,p in enumerate(TEST_MODULI):
        for i in range(3):
            seed=args.seed+170000+100*j+i
            print("Target",p,seed,flush=True)
            model,_,sums,logits,steps=train_target(p,seed)
            model.requires_grad_(False)
            _,*acts=slots(model,p)
            positions={str(s):fit_trial(model,p,sums,logits,acts,seed,s) for s in (0,1)}
            targets.append({"modulus":p,"seed":seed,"grid_accuracy":float(np.mean(logits.argmax(1)==sums)),
                            "training_steps":steps,"positions":positions})
    names=("context_conditioned.py","error_calibration.py","fixed_scale.py","periodic_kernel.py","key_value_audit.py",
           "phase_shift.py","transformer_transfer.py","calibration_sweep.py","blinded.py")
    run={"protocol":"context-conditioned-v0.13","root_seed":args.seed,"targets":targets,
         "runtime":{"cpu":True,"colab":"COLAB_RELEASE_TAG" in os.environ,"torch":str(torch.__version__),
                    "numpy":np.__version__,"sha256":{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                                     for f in names}}}
    args.output.write_text(json.dumps(run,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
