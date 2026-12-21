"""Audit score masks, diagnostic controls and matched complement dose."""
import hashlib,json,math,re,sys
from pathlib import Path

paths=[Path(p) for p in sys.argv[1:]]
run,lock,prev,original=[json.loads(p.read_text()) for p in paths]
assert run["manifest_sha"]==hashlib.sha256(paths[1].read_bytes()).hexdigest()
assert run["model_sha"]==prev["model_sha"]
indexed=lambda rows:{r["pair_sha"]:r for r in rows}
rows=indexed(run["rows"])
copies=indexed(run["identity"])
prevs=indexed(prev["rows"])
pnames={x["pair_sha"]:x for x in prev["identity"] if x["template"]=="City: {}\nCity:"}
train=[p for a in lock["train"].values() for p in a]
assert len(train)==len(set(train))==46
assert len(rows)==len(run["rows"])==42 and set(rows)==set(lock["diagnostic"])==set(prevs)
hold=set(indexed(original["reserve"]))
assert not hold&set(train) and not hold&set(rows) and not set(train)&set(rows)
assert len(copies)==len(run["identity"])==12 and set(copies)=={k for k,v in rows.items() if v["attr"]=="Country"}
assert set(run["fit"])==set(lock["arms"])
assert all(len(h)==lock["steps"] and all(row["gradient"]>0 and math.isfinite(row["gradient"]) for row in h)
           for h in run["fit"].values())
arms=list(next(iter(rows.values()))["ok"])
summary={}
for a in arms:
    count=dict(country=0,other=0,city=0,joint=0,other_lost_vs_no_edit=0,gained_joint_vs_complement=0,lost_joint_vs_complement=0)
    for h,r in rows.items():
        assert r["gold"]==prevs[h]["target"] and r["attr"]==prevs[h]["attr"]
        assert math.isclose(r["doses"]["city_complement8"],r["doses"]["complement8"],rel_tol=1e-5)
        if a in ("no_edit","full14"):
            assert r["ids"][a]==prevs[h]["ids"][a]
        ok=all(t<0 or t==2 or t==y for t,y in zip(r["gold"],r["ids"][a],strict=True))
        assert ok==r["ok"][a]
        if r["attr"]=="Country":
            city=copies[h];txt=city["outputs"][a]; name,donor=city["names"]
            assert [name,donor]==[pnames[h]["recipient"],pnames[h]["donor"]]
            prefix=(lambda n:bool(re.match(r"^\W*"+re.escape(n.casefold())+r"(?![\w-])",txt.casefold())))
            assert prefix(name)==city["recipient"][a] and prefix(donor)==city["donor"][a]
            if a in ("no_edit","full14"):assert city["recipient"][a]==pnames[h]["retains"][a]
            count["country"]+=ok
            count["city"]+=city["recipient"][a]
            jt=ok and city["recipient"][a]
            base=r["ok"]["complement8"] and city["recipient"]["complement8"]
            count["joint"]+=jt
            count["gained_joint_vs_complement"]+=jt>base
            count["lost_joint_vs_complement"]+=jt<base
        else:
            count["other"]+=ok
            count["other_lost_vs_no_edit"]+=not ok and r["ok"]["no_edit"]
    summary[a]=count
print(json.dumps(summary,indent=2))
