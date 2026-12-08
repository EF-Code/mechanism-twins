"""Fit compact key/value directions for output risk, not just activation agreement."""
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
from periodic_kernel import EXTRA, OFFSETS, select_curves
from phase_shift import harmonics, measure
from transformer_transfer import D, TEST_MODULI, train_target

ROOTS = (4273, 4927)
DOSES = (0., .0625, .125, .25, .50, 1.)
FIT_DOSE = .50
STEPS = 120
BATCH = 192


def tensor(a):
    return torch.as_tensor(a,dtype=torch.float32)


def fit_trial(model,p,sums,logits,acts,seed,pos):
    res,q,k,v=acts
    fit,cal,held,attempt=split(p,seed,pos)
    table_ix=np.arange(p)*(p if pos==0 else 1)
    table=np.concatenate([arr[table_ix,pos].reshape(p,D).numpy() for arr in (k,v)],axis=1).astype(np.float64)
    mu=table[fit].mean(0)
    centered=table-mu
    std=np.repeat(np.sqrt(np.square(centered[fit].reshape(-1,2,D)).mean(axis=(0,2))),D)
    (_,choice),_=select_curves(centered/std,fit,cal,p)
    x=np.column_stack([harmonics(np.arange(p),f,p) for f in choice["config"]])
    x -= x[fit].mean(0)
    w0=tensor(np.linalg.lstsq(x[fit],centered[fit]/std,rcond=None)[0])
    std_t=tensor(std)
    fit_reference=fit_scales(table,fit,p)

    def make(ids,offsets):
        base,donor,old,new,shift=queries(ids,offsets,p,pos)
        a=np.asarray([fit_reference[int(d)][0] for d in shift])
        return (base,donor,shift,tensor(x[new]-x[old]),tensor(a),torch.as_tensor(sums[donor]))

    train=make(fit,OFFSETS)
    tuning=make(cal,OFFSETS)
    test=make(held,OFFSETS+EXTRA)
    base0,donor0,_,xf,sf,yf=train
    donor_delta=tensor((table[donor0 % p if pos else donor0 // p]-
                        table[base0 % p if pos else base0 // p]).reshape(-1,2,D))
    truth_unit=normalize(donor_delta,dim=2,eps=1e-10)
    vocab=torch.arange(p)
    circum=(vocab[None,:]-yf[:,None])%p
    cost=torch.minimum(circum,p-circum).float()/(p//2)

    def edit_unit(features,w):
        return normalize(((features@w)*std_t).reshape(-1,2,D),dim=2,eps=1e-10)

    def replay(base,delta=None,donor=None):
        kk,vv=k[base].clone(),v[base].clone()
        if donor is not None:
            kk[:,pos],vv[:,pos]=k[donor,pos],v[donor,pos]
        elif delta is not None:
            slot=(torch.arange(3)==pos)[None,:,None,None]
            kk=kk+slot*delta[:,0].reshape(-1,1,2,D//2)
            vv=vv+slot*delta[:,1].reshape(-1,1,2,D//2)
        a=softmax(torch.einsum("nhd,nshd->nsh",q[base],kk)/(D//2)**0.5,dim=1)
        c=torch.einsum("nsh,nshd->nhd",a,vv).reshape(-1,D)
        return model.decode(res[base]+model.attention.out_proj(c))

    w_candidates={"activation_ls":w0}
    training_info={}
    for name in ("activation_angular","output_risk","mixed"):
        w=w0.clone().requires_grad_(True)
        opt=torch.optim.Adam([w],lr=.012)
        rng=np.random.default_rng(1600000+seed+pos)
        losses=[]
        for _ in range(STEPS):
            i=rng.choice(len(base0),min(BATCH,len(base0)),replace=False)
            unit=edit_unit(xf[i],w)
            ang=(1-(unit*truth_unit[i]).sum(2)).mean()
            shrink=(w-w0).square().mean()
            if name=="activation_angular":
                loss=ang+.01*shrink
            else:
                z=replay(base0[i],unit*sf[i,:,None]*FIT_DOSE)
                # A soft distribution over all sums supplies differentiable circular risk.
                risk=(softmax(z,dim=1)*cost[i]).sum(1).mean()
                loss=risk+.15*cross_entropy(z,yf[i])+.01*shrink
                if name=="mixed":
                    loss=loss+.25*ang
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        w_candidates[name]=w.detach()
        training_info[name]=[float(np.mean(losses[:10])),float(np.mean(losses[-10:]))]

    @torch.no_grad()
    def evaluate():
        origin,donor,step,xt,st,yt=test
        yt=yt.numpy()
        initial=sums[origin]
        reverse=(initial-step)%p
        clean=replay(origin).numpy()
        full=replay(origin,donor=donor).numpy()
        assert np.allclose(clean,logits[origin],rtol=.0003,atol=.002)
        assert np.allclose(full,logits[donor],rtol=.0003,atol=.002)
        def absolute_error(y,target):
            d=(y.argmax(1)-target)%p
            return np.minimum(d,p-d)
        reference=absolute_error(clean,yt)
        tbase,tdonor,_,xc,sc,yc=tuning
        yc=yc.numpy()
        batches={"unchanged":(clean,0.),"full_replay":(full,1.)}
        selection={}
        for name,ww in w_candidates.items():
            uc,ut=edit_unit(xc,ww),edit_unit(xt,ww)
            scale_err=float((ut.norm(dim=2)-1).abs().max())
            assert scale_err<.00001
            choices=[float(absolute_error(replay(tbase,uc*sc[:,:,None]*d).numpy(),yc).mean()) for d in DOSES]
            magnitude=DOSES[int(np.argmin(choices))]
            selection[name]={"tuning_mean_errors":choices,"chosen_dose":magnitude}
            batches[name+"_fixed"]=(replay(origin,ut*st[:,:,None]*FIT_DOSE).numpy(),FIT_DOSE)
            batches[name+"_tuned"]=(replay(origin,ut*st[:,:,None]*magnitude).numpy(),magnitude)
        results={}
        for group,mask in (("primary",np.isin(step,OFFSETS)),("extra_offsets",np.isin(step,EXTRA))):
            scores={}
            for name,(y,dose) in batches.items():
                change=(absolute_error(y,yt)-reference)[mask]
                row=measure(y[mask],yt[mask],reverse[mask],initial[mask],p)
                row.update({"improved":int(sum(change<0)),"harmed":int(sum(change>0)),
                            "edited":int(sum(mask)) if dose else 0})
                scores[name]=row
            results[group]=scores
        return selection,results,float(np.abs(full-logits[donor]).max())

    selection,metrics,replay_err=evaluate()
    return {"fit":fit.tolist(),"tune":cal.tolist(),"held":held.tolist(),"attempt":attempt,
            "directions":choice["config"],"fit_probes":len(base0),"tuning_probes":len(tuning[0]),
            "train_losses":training_info,"tuning":selection,"metrics":metrics,"replay_error":replay_err}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed",type=int,choices=ROOTS,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(1)
    targets=[]
    for j,p in enumerate(TEST_MODULI):
        for i in range(3):
            seed=args.seed+140000+100*j+i
            print("Target",p,seed,flush=True)
            model,_,sums,logits,steps=train_target(p,seed)
            model.requires_grad_(False)
            _,*acts=slots(model,p)
            positions={str(s):fit_trial(model,p,sums,logits,acts,seed,s) for s in (0,1)}
            targets.append({"modulus":p,"seed":seed,"grid_accuracy":float(np.mean(logits.argmax(1)==sums)),
                            "training_steps":steps,"positions":positions})
    names=("intervention_aware.py","error_calibration.py","fixed_scale.py","periodic_kernel.py","key_value_audit.py",
           "phase_shift.py","transformer_transfer.py","calibration_sweep.py","blinded.py")
    run={"protocol":"intervention-aware-v0.12","root_seed":args.seed,"targets":targets,
         "runtime":{"cpu":True,"colab":"COLAB_RELEASE_TAG" in os.environ,"torch":str(torch.__version__),
                    "numpy":np.__version__,"sha256":{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                                     for f in names}}}
    args.output.write_text(json.dumps(run,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
