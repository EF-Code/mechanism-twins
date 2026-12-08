"""Audit edit directions under independently prescribed key/value magnitudes."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from key_value_audit import slots
from phase_shift import measure
from transformer_transfer import D, TEST_MODULI, train_target

from periodic_kernel import EXTRA, OFFSETS, select_curves

ROOTS = (1877, 2411)
DOSES = (("025", .25), ("050", .50), ("100", 1.0))


def fit_scales(table, fit, p):
    """Median fit displacement per signed offset and block; pool if fewer than three pairs."""
    pooled = (table[fit,None] - table[None,fit]).reshape(len(fit),len(fit),2,D)
    pool = np.median(np.linalg.norm(pooled[~np.eye(len(fit),dtype=bool)],axis=2),axis=0)
    by_offset = {}
    known = set(fit.tolist())
    for d in OFFSETS+EXTRA:
        old = np.asarray([a for a in fit if (a+d)%p in known],dtype=int)
        n = len(old)
        candidates = (table[(old+d)%p]-table[old]).reshape(n,2,D)
        scale = np.median(np.linalg.norm(candidates,axis=2),axis=0) if n>=3 else pool
        by_offset[d] = (scale, n)
    return by_offset


def at_scale(edit, scale):
    block = edit.reshape(-1,2,D)
    norm = np.linalg.norm(block,axis=2,keepdims=True)
    return (np.divide(block,norm,out=np.zeros_like(block),where=norm>1e-12)*scale[:,:,None]).reshape(-1,2*D)


def diagnostic(edit, truth):
    a,b = (x.reshape(-1,2,D) for x in (edit,truth))
    n = np.linalg.norm(a,axis=2)
    prod = n*np.linalg.norm(b,axis=2)
    cos = np.divide((a*b).sum(axis=2),prod,out=np.zeros_like(n),where=prod>1e-12)
    return {"probes":len(a),"norm_sum":n.sum(0).tolist(),
            "cosine_sum":cos.sum(0).tolist(),"valid_direction":(prod>1e-12).sum(0).tolist()}


@torch.no_grad()
def audit(model,p,sums,logits,acts,pos,rng):
    res,q,k,v=acts
    fit,select,held=np.split(rng.permutation(p),[p//2,7*p//10])
    ix=np.arange(p)*(p if pos==0 else 1)
    table=np.concatenate([x[ix,pos].reshape(p,D).numpy() for x in (k,v)],axis=1).astype(np.float64)
    centered=table-table[fit].mean(axis=0)
    scales=np.repeat(np.sqrt(np.square(centered[fit].reshape(-1,2,D)).mean(axis=(0,2))),D)
    z=centered/scales
    (f,fi),(u,ui)=select_curves(z,fit,select,p)
    held_set=set(held.tolist())
    rows=[]
    for old in held:
        for d in OFFSETS+EXTRA:
            new=(old+d)%p
            if new not in held_set:
                continue
            for other in range(p):
                a,b=(old*p+other,new*p+other) if pos==0 else (other*p+old,other*p+new)
                rows.append((a,b,old,new,d))
    origin,donor,old,new,d=np.asarray(rows).T
    assert np.isin(old,held).all() and np.isin(new,held).all()
    fd=(f[new]-f[old])*scales
    ud=(u[new]-u[old])*scales
    scales_by_offset=fit_scales(table,fit,p)
    sizes=np.asarray([scales_by_offset[int(di)][0] for di in d])
    truth=table[new]-table[old]
    noise_rng=np.random.default_rng(538100+int(rng.integers(2**30)))
    random=noise_rng.standard_normal((p,p,2*D))[old,new]
    edits={"fourier":fd,"kernel":ud,"donor":truth,"random":random}
    unit={name:at_scale(edit,sizes) for name,edit in edits.items()}
    err=[]
    for name,edit in unit.items():
        n=np.linalg.norm(edits[name].reshape(-1,2,D),axis=2)>1e-12
        attained=np.linalg.norm(edit.reshape(-1,2,D),axis=2)
        err.append(float(np.abs(attained-sizes*n).max()))
    error=max(err)
    assert error<1e-10

    def replay(edit=None, full=False):
        kk,vv=k[origin].clone(),v[origin].clone()
        if full:
            kk[:,pos],vv[:,pos]=k[donor,pos],v[donor,pos]
        elif edit is not None:
            a,b=np.split(edit,2,axis=1)
            kk[:,pos]+=torch.as_tensor(a,dtype=k.dtype).reshape(-1,2,D//2)
            vv[:,pos]+=torch.as_tensor(b,dtype=v.dtype).reshape(-1,2,D//2)
        w=torch.softmax(torch.einsum("nhd,nshd->nsh",q[origin],kk)/(D//2)**0.5,dim=1)
        h=torch.einsum("nsh,nshd->nhd",w,vv).reshape(-1,D)
        return model.decode(res[origin]+model.attention.out_proj(h)).numpy()
    base,full=replay(),replay(full=True)
    assert np.allclose(base,logits[origin],rtol=.0003,atol=.002)
    assert np.allclose(full,logits[donor],rtol=.0003,atol=.002)
    output={"unchanged":base,"full_replay":full,"fourier_unmatched":replay(fd),"kernel_unmatched":replay(ud)}
    for tag,scale in DOSES:
        for name in ("fourier","kernel","donor","random"):
            output[name+"_"+tag]=replay(unit[name]*scale)
    output["fourier_wrong_direction"]=replay(-.5*unit["fourier"])
    output["kernel_wrong_direction"]=replay(-.5*unit["kernel"])
    initial,target=sums[origin],sums[donor]
    reverse=(initial-d)%p
    def score(mask):
        return {n:measure(y[mask],target[mask],reverse[mask],initial[mask],p) for n,y in output.items()}
    primary=np.isin(d,OFFSETS)
    diagnostics={g:{name:diagnostic(edit[take],truth[take])
                    for name,edit in {**edits,"fourier_fixed":unit["fourier"],"kernel_fixed":unit["kernel"]}.items()}
                 for g,take in (("primary",primary),("extra_offsets",~primary))}
    return {"scale_by_offset":{str(di):{"norms":n.tolist(),"fit_pairs":c} for di,(n,c) in scales_by_offset.items()},
            "diagnostics":diagnostics,"fit":fit.tolist(),"validation":select.tolist(),"held":held.tolist(),"fourier":fi,"kernel":ui,
            "max_norm_error":error,"max_replay_error":float(np.abs(full-logits[donor]).max()),
            "primary":score(np.isin(d,OFFSETS)),"extra_offsets":score(np.isin(d,EXTRA))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=ROOTS)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    targets=[]
    for j,mod in enumerate(TEST_MODULI):
        for i in range(3):
            seed=a.seed+90000+100*j+i
            print("Target",mod,seed,flush=True)
            model,_,sums,logits,steps=train_target(mod,seed)
            _,*acts=slots(model,mod)
            rng=np.random.default_rng(980000+seed)
            pos={str(i):audit(model,mod,sums,logits,acts,i,rng) for i in (0,1)}
            targets.append({"modulus":mod,"seed":seed,"grid_accuracy":float(np.mean(logits.argmax(1)==sums)),
                            "training_steps":steps,"positions":pos})
    files=("fixed_scale.py","periodic_kernel.py","key_value_audit.py","phase_shift.py","transformer_transfer.py",
           "calibration_sweep.py","blinded.py")
    output={"protocol":"fixed-scale-v0.10","root_seed":a.seed,"targets":targets,
            "runtime":{"cpu":True, "colab":"COLAB_RELEASE_TAG" in os.environ,"torch":str(torch.__version__),
                       "numpy":np.__version__,"sha256":{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                                       for f in files}}}
    a.output.write_text(json.dumps(output,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
