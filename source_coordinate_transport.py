"""Prospective source-conditioned coordinate transport under equal displacement."""
import json
from pathlib import Path
import numpy as np
from frozen_polarity_bridge import Bert,FIT,HELD as FIRST,BASE_SHA,VOCAB_SHA,sha,checkpoint,examples,interfaces,frozen_delta,stats
from calibrated_polarity_bridge import CAL,HELD as SECOND,dual_ci
from base_calibrated_scale import TEST as THIRD
from collateral_polarity_geometry import TEST as FOURTH

TEST=(("flower","stone","bottle","floor","island","paper","winter","summer"),(
 ("true","false"),("real","fake"),("solid","liquid"),("simple","complex"),
 ("ordinary","strange"),("glad","upset")))
GEOM=(CAL[0][:3],CAL[1][:3])
POS=4
SCALE=8.
WIDTH=6
PENALTY=25.
EPS=.25

def run(m):
    for old in (FIT,FIRST,CAL,SECOND,THIRD,FOURTH):
        if set(old[0])&set(TEST[0]) or {w for pair in old[1] for w in pair}&{w for pair in TEST[1] for w in pair}:
            raise ValueError("held cohort overlaps an earlier split")
    def collection(split):
        rows, names, signs=examples(split)
        ids=np.array([[m.vocab[a],m.vocab[b]] for _,a,b,_ in names])
        return m.capture(rows),ids,signs,names
    def score(x):
        return np.concatenate([m.score(x[i:i+12]) for i in range(0,len(x),12)])
    def edited(x,v):
        y=x.copy(); y[:,POS]+=v.astype(np.float32); return score(y)
    def margin(y,ids):
        i=np.arange(len(y)); return y[i,ids[:,0]]-y[i,ids[:,1]]
    def collateral(delta,ids):
        o=delta.copy(); o[np.arange(len(o))[:,None],ids]=0
        return np.sqrt(np.square(o,dtype=np.float64).sum(axis=1)/(o.shape[1]-2))
    fit,_,y,_=collection(FIT)
    x=fit[:,POS]
    difference=x[np.arange(len(x))^1]-x
    basis=np.linalg.svd(difference,full_matrices=False)[2][:WIDTH].T
    center,enc,dec=interfaces(x,y,"shared")
    lmean,lenc,ldec=interfaces(x,y,"linear")
    def code(v):
        return frozen_delta((v[:,POS]-center)@enc,"shared")
    g,gi,_,_=collection(GEOM)
    gz=(g[np.arange(len(g))^1,POS]-g[:,POS])@basis
    J=np.stack([(edited(g,EPS*q)-edited(g,-EPS*q))/(2*EPS) for q in basis.T],axis=-1)
    ix=np.arange(len(g))
    contrast=J[ix,gi[:,0]]-J[ix,gi[:,1]]
    J[ix[:,None],gi]=0
    bg=score(g)
    refg=edited(g,g[ix^1,POS]-g[:,POS])
    target=margin(refg-bg,gi)
    design=np.einsum("nj,ni->nji",gz,contrast).reshape(len(g),WIDTH*WIDTH)
    gram=design.T@design/len(g)
    j=np.einsum("nj,nvi->nvji",gz,J).reshape(-1,WIDTH*WIDTH)
    noise=j.T@j/(len(g)*(J.shape[1]-2))
    ridge=np.trace(gram)/(WIDTH*WIDTH)*.05+1e-10
    rhs=design.T@target/len(g)
    def solve(beta):
        return np.linalg.solve(gram+beta*noise+ridge*np.eye(WIDTH*WIDTH),rhs).reshape(WIDTH,WIDTH)
    plain,guard=solve(0),solve(PENALTY)
    x,ids,_,names=collection(TEST)
    n=np.arange(len(x))
    baseline=score(x)
    ref=edited(x,x[n^1,POS]-x[:,POS])
    z=code(x)
    shared=SCALE*z[:,None]*dec
    norm=np.linalg.norm(shared,axis=1)
    def match(x):
        return x*(norm/np.maximum(np.linalg.norm(x,axis=1),1e-12))[:,None]
    linear=frozen_delta((x[:,POS]-lmean)@lenc,"linear")[:,None]*ldec
    src=(x[n^1,POS]-x[:,POS])@basis
    predictions={"untouched":baseline,"fp32_donor":ref,"scalar":edited(x,shared),
                 "scalar_linear":edited(x,match(linear)),
                 "direct_rank6_projection":edited(x,match(src@basis.T)),
                 "unpenalized_rank6":edited(x,match(src@plain@basis.T)),
                 "penalized_rank6":edited(x,match(src@guard@basis.T))}
    ma=margin(ref,ids)
    arms={}
    primary={}
    for a,p in predictions.items():
        e=np.abs(margin(p,ids)-ma)
        drift=collateral(p-baseline,ids)
        outcomes=e+2*drift
        primary[a]=outcomes
        arms[a]={**stats(p,ref,baseline,ids),"joint_mean":float(outcomes.mean()),
                 "per_case_joint":outcomes.tolist(),"per_case_collateral":drift.tolist()}
    paired={}
    shape=(len(TEST[0]),len(TEST[1]),2)
    for a,s in primary.items():
        d=(primary["penalized_rank6"]-s).reshape(shape)
        paired[a]={"difference":float(d.mean()),"ci95":dual_ci(d,np.ones(shape,dtype=bool))}
    return {"held_rows":names,"geometry_rows":len(g),"arms":arms,"paired":paired}

if __name__=="__main__":
    if sha("base.safetensors")!=BASE_SHA or sha("vocab.txt")!=VOCAB_SHA:
        raise ValueError("checksum mismatch")
    vocab={w:i for i,w in enumerate(Path("vocab.txt").read_text().splitlines())}
    print(json.dumps(run(Bert(checkpoint("base.safetensors"),vocab,12,12)),allow_nan=False))
