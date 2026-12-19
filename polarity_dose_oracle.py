"""Exploratory calibration-only donor-direction oracle; not a held-out score."""
import json
from pathlib import Path
import numpy as np
from calibrated_polarity_bridge import CAL
from frozen_polarity_bridge import Bert, checkpoint, examples, FIT, MODELS, interfaces, frozen_delta

def run(model, site):
    t,_,y=examples(FIT)
    train=model.capture(t)
    t, rows,_=examples(CAL)
    x=model.capture(t)
    ids=np.array([[model.vocab[a],model.vocab[b]] for _,a,b,_ in rows])
    ix=np.arange(len(x))
    def margin(q):
        logits=np.concatenate([model.score(q[i:i+12]) for i in range(0,len(q),12)])
        return logits[ix,ids[:,0]]-logits[ix,ids[:,1]]
    h=x[:,site]
    native=h[ix^1]-h
    baseline=margin(x)
    def apply(d):
        q=x.copy(); q[:,site]+=d.astype(np.float32)
        return margin(q)
    ref=apply(native)
    eligible=baseline*ref<0
    ctr,enc,dec=interfaces(train[:,site],y,"shared")
    d=frozen_delta((h-ctr)@enc,"shared")[:,None]*dec
    dose=np.linalg.norm(d,axis=1)
    true_norm=np.linalg.norm(native,axis=1)
    methods={"shared":d,"oracle_direction_equal_dose":native*(dose/np.maximum(true_norm,1e-10))[:,None],
             "shared_direction_full_donor_dose":d*(true_norm/np.maximum(dose,1e-10))[:,None]}
    before=ref-baseline
    ret={}
    for k,v in methods.items():
        result=apply(v)
        effect=result-baseline
        ret[k]={"hits":int(((result*baseline<0)&eligible).sum()),
                "extra":int(((result*baseline<0)&~eligible).sum()),
                "signed_effect_recovery":float((effect*np.sign(before)).sum()/np.abs(before).sum()),
                "mae":float(np.abs(result-ref).mean())}
    return {"site":site,"rows":len(x),"positive":int(eligible.sum()),
            "median_shared_to_donor_norm":float(np.median(dose/np.maximum(true_norm,1e-10))),"methods":ret}

if __name__=="__main__":
    v={w:i for i,w in enumerate(Path("vocab.txt").read_text().splitlines())}
    out={}
    for name,site in (("tiny",8),("base",4)):
        _,_,depth,heads=MODELS[name]
        out[name]=run(Bert(checkpoint(Path(name+".safetensors")),v,depth,heads),site)
    print(json.dumps(out,indent=2))
