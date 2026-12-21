"""Describe dose and off-target donor-answer transfer without new model calls."""
import argparse,json,statistics
from pathlib import Path

from route_probe import allocate,read_inputs,pair

def summarize(result,data,ravel,model):
    import sys
    sys.path.insert(0,str(ravel/'src'))
    from datasets import Dataset,disable_progress_bar
    from transformers import AutoTokenizer
    from utils.dataset_utils import get_dataloader
    disable_progress_bar()
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True,padding_side="left")
    tok.pad_token=tok.eos_token
    panels,_=allocate(*read_inputs(data))
    rows={pair(r):r for attr,r in panels["calibration"]}
    rec=json.loads(result.read_text())
    other=[r for r in rec["rows"] if r["attr"]!="Country"]
    ds=Dataset.from_list([{**rows[x["pair_sha"]],"label":"0"+rows[x["pair_sha"]]["label"],
                       "inv_label":"0"+rows[x["pair_sha"]]["inv_label"]} for x in other])
    batch=next(iter(get_dataloader(ds,tok,len(ds),48,6,first_n=3,shuffle=False)))
    official=batch["labels"].tolist()
    assert batch["base_labels"].tolist()==[r["target"] for r in other]
    hit=lambda x,y: all(a==b or b<0 or b==tok.pad_token_id for a,b in zip(x,y))
    hits={k:sum(hit(x["ids"][k],d) for x,d in zip(other,official)) for k in rec["summary"]}
    by_fold={f:{k:[int(sum(r["correct"][k] for r in rec["rows"] if r["fold"]==f and (r["attr"]=="Country")==c))
                   for c in (True,False)] for k in rec["summary"]} for f in range(3)}
    frac=[r["dose"]["null8"]/r["dose"]["full14"] for r in rec["rows"]]
    return {"other_donor_hits":hits,"fold_targets_and_other_hits":by_fold,
            "fraction_full_dose_remaining":{"min":min(frac),"median":statistics.median(frac),"max":max(frac)}}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("result","data","ravel","model"):p.add_argument(n,type=Path)
    a=p.parse_args()
    print(json.dumps(summarize(a.result,a.data,a.ravel,a.model),indent=2))
