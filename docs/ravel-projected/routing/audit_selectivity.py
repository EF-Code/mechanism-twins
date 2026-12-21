"""Recompute the paired greedy outcomes, route parity and dose checks."""
import argparse,json,math
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    for arg in ("new","old","lock"): p.add_argument(arg,type=Path)
    a=p.parse_args()
    n,o,l=[json.loads(f.read_text()) for f in (a.new,a.old,a.lock)]
    ids=lambda d:{r["pair_sha"]:r for r in d}
    nn,oo,ll=ids(n["rows"]),ids(o["rows"]),ids(l["calibration"])
    assert set(nn)==set(oo)==set(ll) and len(nn)==len(n["rows"])==42
    assert not (set(nn)&set(ids(l["reserve"])))
    assert all(n[k]==o[k] for k in ("model_sha","manifest_sha","precision","pin"))
    arms=list(n["summary"])
    want={k:{"target_hits":0,"target_gained_vs_attenuate":0,
             "target_lost_vs_attenuate":0,"other_hits":0,"other_lost_vs_no_edit":0,
             "other_gained_vs_attenuate":0,"other_lost_vs_attenuate":0} for k in arms}
    folds={0:{},1:{},2:{}}
    for key,r in nn.items():
        prev=oo[key]
        assert r["target"]==prev["target"]
        assert r["template"]==ll[key]["base_format"]
        assert r["attr"]==ll[key]["attribute"]
        folds[r["fold"]].setdefault(r["attr"],set()).add(r["template"])
        for k,old in [("no_edit","no_edit"),("full14","entity14")]:
            assert r["ids"][k]==prev["ids"][old],(key,k)
        for k in ["random_null8","attenuate"]:
            assert math.isclose(r["dose"]["null8"],r["dose"][k],rel_tol=1e-5)
        assert math.isclose(r["dose"]["full14"]**2,r["dose"]["null8"]**2+r["dose"]["removed_component"]**2,rel_tol=1e-5)
        scores={}
        for k in arms:
            gold=r["target"][-3:]
            valid=[i for i,x in enumerate(gold) if x>=0 and x!=2]
            scores[k]=int(all(r["ids"][k][-3:][i]==gold[i] for i in valid))
            assert valid and scores[k]==r["correct"][k],(key,k,r["ids"][k],gold)
            assert gold and scores[k]==r["correct"][k],(key,k,r["ids"][k],gold)
        for k in arms:
            b=scores[k]; att=scores["attenuate"]
            w=want[k]
            if r["attr"]=="Country":
                w["target_hits"]+=b
                w["target_gained_vs_attenuate"]+=b>att
                w["target_lost_vs_attenuate"]+=b<att
            else:
                w["other_hits"]+=b
                w["other_lost_vs_no_edit"]+=b<scores["no_edit"]
                w["other_gained_vs_attenuate"]+=b>att
                w["other_lost_vs_attenuate"]+=b<att
    for attr in folds[0]:
        assert len(set.union(*(fold[attr] for fold in folds.values())))==3
        assert all(len(fold[attr])==1 for fold in folds.values())
    for arm, report in want.items():
        summary=n["summary"][arm]
        assert report["target_hits"]==summary["Country"]
        assert report["other_hits"]==sum(v for k,v in summary.items() if k!="Country")
    print(json.dumps(want,indent=2))
if __name__=="__main__":main()
