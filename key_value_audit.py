"""Factorial counterfactuals for the keys and values of a single operand."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from phase_shift import DELTAS, measure
from transformer_transfer import D, TEST_MODULI, train_target

ROOT_SEEDS=(503,1201)


@torch.no_grad()
def slots(model,p):
    i=np.arange(p*p)
    ids=torch.from_numpy(np.column_stack((i//p,i%p,np.full_like(i,p))))
    x=model.token(ids)+model.position
    z=model.ln1(x)
    wq,wk,wv=model.attention.in_proj_weight.chunk(3)
    bq,bk,bv=model.attention.in_proj_bias.chunk(3)
    q=linear(z[:,2],wq,bq).reshape(-1,2,D//2)
    k=linear(z,wk,bk).reshape(-1,3,2,D//2)
    v=linear(z,wv,bv).reshape(-1,3,2,D//2)
    return ids,x[:,2],q,k,v


def query_pairs(p,rng,position):
    # Keep the same held-identity query construction as the phase study.
    perm=rng.permutation(p)
    _,_,held=np.split(perm,[p//2,7*p//10])
    kept=set(held.tolist())
    row=[]
    for old in held.tolist():
        for step in DELTAS:
            new=(old+step)%p
            if new not in kept:
                continue
            for other in range(p):
                aa,bb=(old,other) if position==0 else (other,old)
                cc,dd=(new,other) if position==0 else (other,new)
                row.append((p*aa+bb,p*cc+dd,step))
    if not row:
        raise RuntimeError("empty held-identity probe split")
    return np.asarray(row).T, held.tolist()


def overlaps(yk,yv,y1,target):
    k,v,j=yk==target,yv==target,y1==target
    return {"neither_single_exact_joint_exact":int(sum(~k & ~v & j)),
            "key_only_exact_joint_exact":int(sum(k & ~v & j)),
            "value_only_exact_joint_exact":int(sum(~k & v & j)),
            "both_singles_exact_joint_exact":int(sum(k & v & j)),
            "joint_not_exact":int(sum(~j))}


@torch.no_grad()
def analyze_position(model,p,logits,sums,residual,q,k,v,pos,rows):
    (origin,donor,d),held=rows
    k0=k[origin]
    v0=v[origin]
    k1=k0.clone()
    v1=v0.clone()
    k1[:,pos]=k[donor,pos]
    v1[:,pos]=v[donor,pos]
    def weights(kk):
        return torch.softmax(torch.einsum("nhd,nshd->nsh",q[origin],kk)/(D//2)**0.5,dim=1)
    w0,w1=weights(k0),weights(k1)
    prod=lambda w,vv:torch.einsum("nsh,nshd->nhd",w,vv)
    c0,ck,cv,cj=prod(w0,v0),prod(w1,v0),prod(w0,v1),prod(w1,v1)
    dk,dv,di=ck-c0,cv-c0,cj-ck-cv+c0
    direct_interaction=prod(w1-w0,v1-v0)
    if not torch.allclose(di,direct_interaction,atol=1e-4,rtol=1e-4):
        raise RuntimeError("mixed term failed algebraic identity")
    def decode(c):
        h=residual[origin]+model.attention.out_proj(c.reshape(-1,D))
        return model.decode(h).numpy()
    out0,outj=decode(c0),decode(cj)
    errors={"recipient":float(np.max(np.abs(logits[origin]-out0))),
            "joint_vs_token":float(np.max(np.abs(logits[donor]-outj))),
            "interaction_identity":float((di-direct_interaction).abs().max())}
    if not all(np.allclose(a,b,atol=0.002,rtol=3e-4)
               for a,b in ((out0,logits[origin]),(outj,logits[donor]))):
        raise RuntimeError(f"manual attention replay failed: {errors}")
    h0=c0.clone()
    h1=c0.clone()
    h0[:,0]=cj[:,0]
    h1[:,1]=cj[:,1]
    batches={"unchanged":out0,"whole_token":logits[donor],
             "key_only":decode(ck),"value_only":decode(cv),"joint_key_value":outj,
             "no_interaction_additive":decode(c0+dk+dv),
             "interaction_only":decode(c0+di),"head_0_joint_only":decode(h0),
             "head_1_joint_only":decode(h1)}
    initial,target=sums[origin],sums[donor]
    reverse=(initial-d)%p
    measures={name:measure(a,target,reverse,initial,p) for name,a in batches.items()}
    overlap=overlaps(batches["key_only"].argmax(1),batches["value_only"].argmax(1),
                     batches["joint_key_value"].argmax(1),target)
    by_shift={}
    for step in DELTAS:
        take=d==step
        if take.any():
            by_shift[str(step)]={name:measure(a[take],target[take],reverse[take],initial[take],p)
                                  for name,a in batches.items()}
    l2=lambda x:float(torch.linalg.vector_norm(x.reshape(len(origin),-1),dim=1).mean())
    return {"queries":len(origin),"held_tokens":held,"metrics":measures,"overlap":overlap,
            "replay_errors":errors,"by_shift":by_shift,
            "context_l2_mean":{"key":l2(dk),"value":l2(dv),"interaction":l2(di),"joint":l2(cj-c0)}}


def test_target(p,seed):
    model,_,sums,logits,steps=train_target(p,seed)
    _,residual,q,k,v=slots(model,p)
    rng=np.random.default_rng(600000+seed)
    pos={str(i):analyze_position(model,p,logits,sums,residual,q,k,v,i,query_pairs(p,rng,i))
         for i in (0,1)}
    return {"target_seed":seed,"modulus":p,"training_steps":steps,
            "full_table_accuracy":float(np.mean(logits.argmax(axis=1)==sums)),"positions":pos}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",required=True,type=int,choices=ROOT_SEEDS)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    targets=[]
    for j,mod in enumerate(TEST_MODULI):
        for i in range(3):
            seed=a.seed+30000+100*j+i
            print("Target",mod,seed,flush=True)
            targets.append(test_target(mod,seed))
    n=Path(__file__)
    r={"protocol":"key-value-factorial-v0.7","root_seed":a.seed,"offsets":DELTAS,"targets":targets,
       "runtime":{"device":"cpu","colab_runtime":"COLAB_RELEASE_TAG" in os.environ,
                  "numpy":np.__version__,"torch":str(torch.__version__),
                  "source_hashes":{f:hashlib.sha256(n.with_name(f).read_bytes()).hexdigest() for f in (
                       "key_value_audit.py","phase_shift.py","transformer_transfer.py","calibration_sweep.py","blinded.py")}}}
    a.output.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
