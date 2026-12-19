"""Prospectively lock a Base-only scale check; fit scalar on calibration."""
import json
from pathlib import Path
import numpy as np
from calibrated_polarity_bridge import CAL, HELD, dual_ci
from frozen_polarity_bridge import (Bert, FIT, BASE_SHA, VOCAB_SHA, checkpoint, examples,
                                     frozen_delta, interfaces, sha, stats)

TEST=(("desert","cloud","mountain","ocean","horse","dog"),(
    ("open","closed"),("loose","tight"),("sharp","blunt"),("curved","straight")))
DOSES=(1.,2.,4.,8.)
POS=4

def run(m):
    for cohort in (FIT,CAL,HELD):
        assert not set(cohort[0]) & set(TEST[0])
        assert not {w for pair in cohort[1] for w in pair}&{w for pair in TEST[1] for w in pair}
    def collect(cohort):
        rows,n,s=examples(cohort)
        i=np.array([[m.vocab[a],m.vocab[b]] for _,a,b,_ in n])
        return m.capture(rows),i,s,n
    fit,_,sign,_=collect(FIT)
    maps={a:interfaces(fit[:,POS],sign,a) for a in ("shared","linear")}
    def dose_math(x,a):
        mean,w,d=maps[a]
        return frozen_delta((x[:,POS]-mean)@w,a)[:,None]*d
    def read(x):
        return np.concatenate([m.score(x[i:i+12]) for i in range(0,len(x),12)])
    def evaluate(x,ids,arms):
        x0=read(x)
        y=x.copy(); y[:,POS]=x[np.arange(len(x))^1,POS]
        ref=read(y)
        ret={"no_edit":stats(x0,ref,x0,ids),"fp32_donor":stats(ref,ref,x0,ids)}
        for a,d in arms.items():
            y=x.copy(); y[:,POS]+=d.astype(np.float32)
            ret[a]=stats(read(y),ref,x0,ids)
        return ret
    x,i,_,_=collect(CAL)
    d=dose_math(x,"shared")
    tune=evaluate(x,i,{str(k):k*d for k in DOSES})
    scale=min(DOSES,key=lambda d:tune[str(d)]["target_effect_mae"])
    x,i,_,names=collect(TEST)
    d,e=dose_math(x,"shared"),dose_math(x,"linear")
    e=e*(np.linalg.norm(d,axis=1)/np.maximum(np.linalg.norm(e,axis=1),1e-12))[:,None]
    arms=evaluate(x,i,{"original_shared":d,"rescaled_shared":scale*d,"rescaled_norm_matched_linear":scale*e})
    b=np.array(arms["no_edit"]["margins"]); ref=b*np.array(arms["fp32_donor"]["margins"])<0
    good=b*np.array(arms["rescaled_shared"]["margins"])<0
    paired={}
    shape=(len(TEST[0]),len(TEST[1]),2)
    for a,r in arms.items():
        p=b*np.array(r["margins"])<0
        r["all_case_agreement"]=int(np.sum(p==ref))
        change=(good.astype(int)-p.astype(int)).reshape(shape)
        agree=((good==ref).astype(int)-(p==ref).astype(int)).reshape(shape)
        paired[a]={"recall_ci":dual_ci(change,ref.reshape(shape)),"all_agreement_ci":dual_ci(agree,np.ones(shape,dtype=bool))}
    return {"scale":scale,"calibration_mae":{str(k):tune[str(k)]["target_effect_mae"] for k in DOSES},
            "held_rows":names,"arms":arms,"paired":paired}

if __name__=="__main__":
    assert sha("base.safetensors")==BASE_SHA and sha("vocab.txt")==VOCAB_SHA
    v={w:i for i,w in enumerate(Path("vocab.txt").read_text().splitlines())}
    print(json.dumps(run(Bert(checkpoint("base.safetensors"),v,12,12)),indent=2))
