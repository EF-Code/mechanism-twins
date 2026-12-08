"""Compare equal-budget Fourier and circular-kernel fits on held operand identities."""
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
from phase_shift import harmonics, match, measure
from transformer_transfer import D, TEST_MODULI, train_target

ROOTS = (733, 1429)
OFFSETS = (-5, -3, -1, 1, 3, 5)
EXTRA = (-4, -2, 2, 4)
LENGTHS = (0.08, 0.16, 0.32, 0.64)
RIDGES = (0.001, 0.03, 0.3)
BUDGET = 12
RANK = 4


def select_curves(z, fit, select, p):
    """Select each family on the same validation identities and squared loss."""
    grid = np.arange(p)
    configs = sorted(itertools.combinations(range(1, (p+1)//2), 2),
                     key=lambda ks: (sum(ks), ks))[:BUDGET]
    fourier, kernel = [], []
    for i, j in configs:
        x = np.column_stack((harmonics(grid, i, p), harmonics(grid, j, p)))
        x -= x[fit].mean(axis=0)
        f = x @ np.linalg.lstsq(x[fit], z[fit], rcond=None)[0]
        fourier.append(((i,j), f))
    for length in LENGTHS:
        g = np.exp(-2*np.sin(np.pi*(grid[:,None]-fit[None,:])/p)**2/length**2)
        k = g[fit]
        centered = g-k.mean(axis=0)-g.mean(axis=1,keepdims=True)+k.mean()
        ev, u = np.linalg.eigh(centered[fit])
        keep = np.argsort(ev)[-RANK:]
        assert (ev[keep] > 0).all()
        x = (centered @ u[:,keep]) / np.sqrt(ev[keep])
        for ridge in RIDGES:
            w = np.linalg.solve(x[fit].T @ x[fit] + ridge*np.eye(RANK), x[fit].T @ z[fit])
            kernel.append(((length,ridge), x@w))
    assert len(fourier)==len(kernel)==BUDGET
    def pick(rows):
        scored=[(float(np.square(f[select]-z[select]).mean()),config,f) for config,f in rows]
        score,config,f=min(scored,key=lambda t:t[0])
        return f, {"config":config,"validation_mse":score, "grid":[[c,s] for s,c,_ in scored]}
    return pick(fourier),pick(kernel)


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
    pairs=[match(a,b) for a,b in zip(np.split(fd,2,axis=1),np.split(ud,2,axis=1))]
    fm,um=(np.concatenate(x,axis=1) for x in zip(*pairs))
    error=max(float(np.abs(np.linalg.norm(a,axis=1)-np.linalg.norm(b,axis=1)).max()) for a,b in pairs)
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
    for tag,scale in (("025",.25),("050",.5),("100",1)):
        output["fourier_"+tag]=replay(fm*scale)
        output["kernel_"+tag]=replay(um*scale)
    initial,target=sums[origin],sums[donor]
    reverse=(initial-d)%p
    def score(mask):
        return {n:measure(y[mask],target[mask],reverse[mask],initial[mask],p) for n,y in output.items()}
    return {"fit":fit.tolist(),"validation":select.tolist(),"held":held.tolist(),"fourier":fi,"kernel":ui,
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
            seed=a.seed+60000+100*j+i
            print("Target",mod,seed,flush=True)
            model,_,sums,logits,steps=train_target(mod,seed)
            _,*acts=slots(model,mod)
            rng=np.random.default_rng(800000+seed)
            pos={str(i):audit(model,mod,sums,logits,acts,i,rng) for i in (0,1)}
            targets.append({"modulus":mod,"seed":seed,"grid_accuracy":float(np.mean(logits.argmax(1)==sums)),
                            "training_steps":steps,"positions":pos})
    files=("periodic_kernel.py","key_value_audit.py","phase_shift.py","transformer_transfer.py",
           "calibration_sweep.py","blinded.py")
    output={"protocol":"periodic-kernel-v0.9","root_seed":a.seed,"targets":targets,
            "runtime":{"cpu":True, "colab":"COLAB_RELEASE_TAG" in os.environ,"torch":str(torch.__version__),
                       "numpy":np.__version__,"sha256":{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                                       for f in files}}}
    a.output.write_text(json.dumps(output,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
