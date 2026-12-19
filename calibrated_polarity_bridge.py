"""Calibrate site on separate nouns/words, then audit a locked held cohort."""
import argparse
import json
from pathlib import Path
import numpy as np
from frozen_polarity_bridge import (MODELS, FIT, VOCAB_SHA, TINY_SHA, BASE_SHA, Bert,
    checkpoint, examples, frozen_delta, interfaces, sha, stats)

CAL = (("room","river","voice","street","house","desk"), (
    ("new","old"),("full","empty"),("short","long"),("heavy","light"),
    ("wet","dry"),("fast","slow")))
HELD = (("town","school","boat","coat","wind","field","shop","road","chair","train"), (
    ("rich","poor"),("soft","hard"),("smooth","rough"),("sweet","sour"),
    ("fair","unfair"),("deep","shallow"),("wide","narrow"),("thick","thin")))
SITES = (4,8,2)
BOOT = 5000

def dual_ci(x, mask, seed=4303):
    """Crossed bootstrap on noun/pair axes; keep both reciprocal rows together."""
    rng = np.random.default_rng(seed)
    n,p,_ = x.shape
    out = []
    for _ in range(BOOT):
        a,b = rng.integers(0,n,n), rng.integers(0,p,p)
        sub = np.ix_(a,b,[0,1])
        m = mask[sub]
        if m.any():
            out.append(float(x[sub][m].mean()))
    return np.quantile(out,[.025,.975]).tolist() if out else None

def run(model):
    partitions = [FIT,CAL,HELD]
    for i,(n,p) in enumerate(partitions):
        for m,q in partitions[:i]:
            assert not set(n)&set(m)
            assert not {w for pair in p for w in pair}&{w for pair in q for w in pair}
    def score(x):
        return np.concatenate([model.score(x[i:i+12]) for i in range(0,len(x),12)])
    def collect(split):
        rows, names, signs = examples(split)
        x = model.capture(rows)
        names = np.array(names)
        ids = np.array([[model.vocab[a],model.vocab[b]] for _,a,b,_ in names])
        return x,names,ids,signs
    def donor(x,pos):
        y=x.copy(); y[:,pos]=x[np.arange(len(x))^1,pos]
        return score(y)
    def margin(x,ids):
        return x[np.arange(len(ids)),ids[:,0]]-x[np.arange(len(ids)),ids[:,1]]
    cal,_,cids,_=collect(CAL)
    cbase=margin(score(cal),cids)
    counts={pos:int((margin(donor(cal,pos),cids)*cbase<0).sum()) for pos in SITES}
    site=max(SITES,key=lambda pos:counts[pos])
    train,_,_,sign=collect(FIT)
    held,names,ids,_=collect(HELD)
    baseline = score(held)
    ref = donor(held,site)
    edits = {}
    for arm in ("shared","linear"):
        center,w,decode=interfaces(train[:,site],sign,arm)
        z=frozen_delta((held[:,site]-center)@w,arm)
        edits[arm]=z[:,None]*decode
    shared=edits["shared"]
    norms=np.linalg.norm(shared,axis=1)
    def match_norm(x):
        return x* (norms/np.maximum(np.linalg.norm(x,axis=1),1e-12))[:,None]
    edits["linear_norm_matched"]=match_norm(edits["linear"])
    shuffled = shared[np.random.default_rng(917).permutation(len(shared))]
    edits["shuffled_norm_matched"]=match_norm(shuffled)
    # Preserve the learned axis and case-specific norm but discard encoded sign.
    axis=interfaces(train[:,site],sign,"shared")[2]
    edits["dose_only_positive"]=norms[:,None]*axis/max(np.linalg.norm(axis),1e-12)
    edits["dose_only_negative"]=-edits["dose_only_positive"]
    prediction={"no_edit":baseline,"fp32_donor":ref}
    for name,delta in edits.items():
        x=held.copy(); x[:,site]+=delta.astype(np.float32)
        prediction[name]=score(x)
    arms={name:stats(x,ref,baseline,ids) for name,x in prediction.items()}
    m0, mr = margin(baseline,ids), margin(ref,ids)
    shape = (len(HELD[0]),len(HELD[1]),2)
    eligible=(m0*mr<0).reshape(shape)
    mae_shared=np.abs(margin(prediction["shared"],ids)-mr)
    flip_shared=(m0*margin(prediction["shared"],ids)<0)
    paired={}
    for name in prediction:
        margin_a=margin(prediction[name],ids)
        diff=flip_shared.astype(int)-(m0*margin_a<0).astype(int)
        mae_diff=(mae_shared-np.abs(margin_a-mr)).reshape(shape)
        paired[name]={
            "shared_minus_arm_eligible_flip_rate": float(diff.reshape(shape)[eligible].mean()) if eligible.any() else None,
            "paired_flip_rate_ci95":dual_ci(diff.reshape(shape),eligible),
            "shared_minus_arm_mae":float(mae_diff.mean()),
            "paired_mae_ci95":dual_ci(mae_diff,np.ones(shape,dtype=bool))}
    return {"calibration_rows":len(cal),"calibration_donor_flips":counts,
            "selected_site":site,"held":HELD,"held_rows":names.tolist(),"arms":arms,"paired":paired}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("vocab","tiny","base","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if sha(a.vocab)!=VOCAB_SHA: raise ValueError("vocabulary hash mismatch")
    vocab={w:i for i,w in enumerate(a.vocab.read_text().splitlines())}
    out={"protocol":"calibrated-frozen-polarity-v1","numpy":np.__version__,"models":{}}
    for name,digest in (("tiny",TINY_SHA),("base",BASE_SHA)):
        path=getattr(a,name)
        if sha(path)!=digest: raise ValueError(name+" hash mismatch")
        model,revision,depth,heads=MODELS[name]
        print(name,flush=True)
        out["models"][name]={"model":model,"revision":revision,"sha256":digest,
                             **run(Bert(checkpoint(path),vocab,depth,heads))}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
