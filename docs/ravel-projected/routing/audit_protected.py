"""Check dose, exact baseline parity and conditional city-repeat scores."""
import json,math,re,sys
from collections import Counter
from pathlib import Path

def check(cur,prev,lock):
    index=lambda x:{r["pair_sha"]:r for r in x}
    n,o,l=index(cur["rows"]),index(prev["rows"]),index(lock["calibration"])
    assert len(n)==len(cur["rows"])==42 and set(n)==set(o)==set(l)
    assert not (set(n)&set(index(lock["reserve"])))
    assert all(cur[k]==prev[k] for k in ("model_sha","precision","pin","manifest_sha"))
    arms=cur["summary"]
    paired={a:Counter() for a in arms}
    for p,row in n.items():
        old=o[p]; assert all(row[k]==old[k] for k in ("attr","fold","target","template"))
        for a in ("no_edit","full14","null8"):
            assert row["ids"][a]==old["ids"][a],(p,a)
        for arm in ("protect4","half_null8"):
            assert math.isclose(row["dose"][arm],row["dose"]["null8"],rel_tol=1e-5)
        gold=row["target"]
        assert any(t>=0 and t!=2 for t in gold)
        score=lambda a:int(all(x<0 or x==2 or x==y for x,y in zip(gold,row["ids"][a],strict=True)))
        for a in arms:
            hit=score(a)
            assert hit==row["correct"][a]
            endpoint="country" if row["attr"]=="Country" else "other"
            paired[a][endpoint]+=hit
            paired[a][endpoint+"_gain_vs_null"]+=hit>score("null8")
            paired[a][endpoint+"_loss_vs_null"]+=hit<score("null8")
            if endpoint=="other":paired[a]["other_loss_vs_no_edit"]+=hit<score("no_edit")
    for a, s in arms.items():
        assert (paired[a]["country"],paired[a]["other"])==(s["Country"],sum(v for k,v in s.items() if k!="Country"))
    ident={}
    texts=cur["identity"]
    assert len(texts)==24 and len({(r["pair_sha"],r["template"]) for r in texts})==24
    for row in texts:
        assert n[row["pair_sha"]]["attr"]=="Country"
        assert n[row["pair_sha"]]["fold"]==row["fold"]
        assert row["recipient"]!=row["donor"]
        hit=lambda st,who: bool(re.match(r"^\W*"+re.escape(who.casefold())+r"(?![\w-])",st.casefold()))
        panel=ident.setdefault(row["template"],{a:Counter() for a in arms})
        for a, st in row["outputs"].items():
            x,y=hit(st,row["recipient"]),hit(st,row["donor"])
            assert x==row["retains"][a] and y==row["copies_donor"][a]
            panel[a]["recipient_hits"]+=x
            panel[a]["donor_hits"]+=y
            panel[a]["baseline_recipient_hits_lost"]+=row["retains"]["no_edit"] and not x
            panel[a]["donor_hits_on_base_correct"]+=row["retains"]["no_edit"] and y
    return {"paired":paired,"repeat":ident}

if __name__=="__main__":
    print(json.dumps(check(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),indent=2))
