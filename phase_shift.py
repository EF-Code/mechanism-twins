"""Test predicted one-operand phase shifts in learned modular-addition attention."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from transformer_transfer import D, TEST_MODULI, train_target

ROOTS = (503, 1201)
DELTAS = (-5, -3, -1, 1, 3, 5)
N_FREQ = 2


def exact_control(p):
    a, b, delta = np.meshgrid(np.arange(p), np.arange(p), DELTAS, indexing="ij")
    z = np.exp((2j*np.pi/p)*np.arange(p))
    exact = (a + b + delta) % p
    left = (z[a]*z[delta % p])*z[b]
    right = z[a]*(z[b]*z[delta % p])
    classify = lambda u: np.argmax(np.real(u[...,None]*z.conjugate()),axis=-1)
    return {"modulus":p,"queries_per_position":int(a.size),
            "left_exact":int(np.sum(classify(left)==exact)),"right_exact":int(np.sum(classify(right)==exact))}


def harmonics(labels,k,p):
    x=labels*(2*np.pi*k/p)
    return np.column_stack((np.cos(x),np.sin(x)))


def build_candidate(table,p,fit,select):
    mu=table[fit].mean(axis=0)
    c=table-mu
    choices=[]
    for k in range(1,(p+1)//2):
        f=harmonics(fit,k,p)
        center=f.mean(axis=0)
        w=np.linalg.lstsq(f-center,c[fit],rcond=None)[0]
        predict=(harmonics(select,k,p)-center)@w
        gain=np.square(c[select]).mean()-np.square(c[select]-predict).mean()
        choices.append((float(gain),k,w))
    best=sorted(choices,key=lambda x:(-x[0],x[1]))[:N_FREQ]
    return [t[1] for t in best],sum(harmonics(np.arange(p),k,p)@w for _,k,w in best)


@torch.no_grad()
def extract(model,p):
    vals=np.arange(p)
    a,b=np.meshgrid(vals,vals,indexing="ij")
    inp=torch.as_tensor(np.column_stack((a.ravel(),b.ravel(),np.full(p*p,p))))
    residual=model.token(inp)+model.position
    x=model.ln1(residual)
    wq,wk,wv=model.attention.in_proj_weight.chunk(3)
    bq,bk,bv=model.attention.in_proj_bias.chunk(3)
    q=linear(x[:,2],wq,bq).reshape(-1,2,D//2)
    keys=linear(x,wk,bk).reshape(-1,3,2,D//2)
    values=linear(x,wv,bv).reshape(-1,3,2,D//2)
    def weights(k):
        return torch.softmax(torch.einsum("bhd,bthd->bth",q,k)/(D//2)**0.5,dim=1)
    attn=weights(keys)
    @torch.no_grad()
    def decode(which,context):
        h=residual[which,2]+model.attention.out_proj(context.reshape(-1,D))
        return model.decode(h).numpy()
    def replay(which):
        return decode(which,torch.einsum("bth,bthd->bhd",attn[which],values[which]))
    real=model(inp[:,:2]).numpy()
    replayed=replay(np.arange(len(inp)))
    replay_error=float(np.abs(real-replayed).max())
    if not np.allclose(real,replayed,atol=0.002,rtol=0.0002):
        raise RuntimeError(f"manual attention replay disagrees: {replay_error}")
    return values,attn,decode,replayed,replay_error


def measure(logits,target,reverse,initial,p):
    guess=logits.argmax(axis=1)
    offset=(guess-target)%p
    return {"count":int(len(guess)),"expected":int(sum(guess==target)),
            "opposite":int(sum(guess==reverse)),"unchanged":int(sum(guess==initial)),
            "circular_error_total":int(np.minimum(offset,p-offset).sum())}


def match(a,b):
    """Attenuate each vector to the smaller L2 norm; never amplify."""
    n=np.linalg.norm(a,axis=1,keepdims=True)
    m=np.linalg.norm(b,axis=1,keepdims=True)
    lim=np.minimum(n,m)
    a=a*np.divide(lim,n,out=np.zeros_like(n),where=n>0)
    b=b*np.divide(lim,m,out=np.zeros_like(m),where=m>0)
    return a,b


def audit(p,seed,root):
    model,_,sums,grid_logits,steps=train_target(p,seed)
    rng=np.random.default_rng(600000+seed)
    values,attn,decode,base,replay_error=extract(model,p)
    results={}
    for position in (0,1):
        table=values[(np.arange(p)*p if position==0 else np.arange(p)),position].reshape(p,D).numpy()
        perm=rng.permutation(p)
        fit,select,held=np.split(perm,[p//2,7*p//10])
        ks,curve=build_candidate(table,p,fit,select)
        _,_,vt=np.linalg.svd(table[fit]-table[fit].mean(axis=0),full_matrices=False)
        pca=vt[:2*N_FREQ].T
        random=np.linalg.qr(rng.normal(size=(D,2*N_FREQ)))[0]
        rec=[]; alt=[]; edits=[]; was=[]
        kept=set(int(t) for t in held)
        for old in held:
            for d in DELTAS:
                new=(old+d)%p
                if int(new) not in kept:
                    continue
                for other in range(p):
                    a,b=(old,other) if position==0 else (other,old)
                    ax,bx=(new,other) if position==0 else (other,new)
                    rec.append(a*p+b); alt.append(ax*p+bx); edits.append(d); was.append(old)
        ids=np.asarray(rec,dtype=np.int64); alt=np.asarray(alt,dtype=np.int64)
        d=np.asarray(edits); old=np.asarray(was)
        if len(ids)==0:
            raise RuntimeError("No held-identity interventions for this split")
        new=(old+d)%p
        initial=sums[ids]; target=sums[alt]; reverse=(initial-d)%p
        context=torch.einsum("bth,bthd->bhd",attn[ids],values[ids])
        # Only this operand's value changes. Attention weights and other positions stay fixed.
        selected_attention=attn[ids,position,:,None]
        def patch(edit):
            e=torch.as_tensor(edit,dtype=torch.float32).reshape(-1,2,D//2)
            return decode(ids,context+selected_attention*e)
        change=table[new]-table[old]
        f=curve[new]-curve[old]
        rev=curve[(old-d)%p]-curve[old]
        pc=(change@pca)@pca.T
        rnd=(change@random)@random.T
        xf,xpc=match(f,pc)
        rf,rr=match(f,rnd)
        vf,vr=match(f,rev)
        batch={"clean_recipient":base[ids],"whole_token_substitution":base[alt],
               "all_value_coordinates":patch(change),"fourier_phase":patch(f),
               "pca_match_fourier":patch(xf),"pca_match_control":patch(xpc),
               "random_match_fourier":patch(rf),"random_match_control":patch(rr),
               "sign_match_forward":patch(vf),"sign_match_reverse":patch(vr)}
        summary={name:measure(logits,target,reverse,initial,p) for name,logits in batch.items()}
        shifts={}
        for delta in DELTAS:
            keep=d==delta
            if keep.any():
                shifts[str(delta)]={name:measure(y[keep],target[keep],reverse[keep],initial[keep],p)
                                    for name,y in batch.items()}
        results[str(position)]={"frequencies":ks,"fit_tokens":fit.tolist(),"selection_tokens":select.tolist(),
            "held_tokens":held.tolist(),"queries":len(ids),"metrics":summary,"by_shift":shifts,
            "edit_match_max_norm_error":float(max(np.abs(np.linalg.norm(a,axis=1)-np.linalg.norm(b,axis=1)).max()
                 for a,b in ((xf,xpc),(rf,rr),(vf,vr))))}
    return {"root_seed":root,"target_seed":seed,"modulus":p,"training_steps":steps,
            "full_table_accuracy":float(np.mean(grid_logits.argmax(axis=1)==sums)),
            "attention_replay_max_error":replay_error,"positions":results}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=ROOTS,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    src=Path(__file__)
    rows=[]
    for j,mod in enumerate(TEST_MODULI):
        for i in range(3):
            seed=a.seed+30000+100*j+i
            print("Auditing",mod,seed,flush=True)
            rows.append(audit(mod,seed,a.seed))
    out={"protocol":"operand-phase-v0.6","root_seed":a.seed,"deltas":DELTAS,"targets":rows,
         "exact_controls":[exact_control(p) for p in TEST_MODULI],
         "runtime":{"device":"cpu","numpy":np.__version__,"torch":str(torch.__version__),
                    "colab_runtime":"COLAB_RELEASE_TAG" in os.environ,
                    "hashes":{f:hashlib.sha256(src.with_name(f).read_bytes()).hexdigest() for f in
                              ("phase_shift.py","transformer_transfer.py","calibration_sweep.py","blinded.py")}}}
    a.output.write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()
