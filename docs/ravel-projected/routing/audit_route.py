"""Validate locked RAVEL receipts; keep cause and isolation separate."""
import collections, hashlib, json, math, sys
from pathlib import Path

def summarize(path,lock_path):
    lock=lock_path.read_bytes()
    manifest=json.loads(lock)
    report=json.loads(path.read_text())
    assert report["manifest_sha"]==hashlib.sha256(lock).hexdigest()
    assert len(report["rows"])==42
    pairs=[r["pair_sha"] for r in report["rows"]]
    assert pairs==[r["pair_sha"] for r in manifest["calibration"]]
    assert not set(pairs)&{r["pair_sha"] for r in manifest["reserve"]}
    assert all(r["ids"]["no_edit"]==r["ids"]["zero14"] for r in report["rows"])
    ans={}
    for arm in report["summary"]:
        by=collections.Counter(); changes=collections.Counter()
        for r in report["rows"]:
            m=[p==g for p,g in zip(r["ids"][arm],r["target"],strict=True) if g>=0 and g!=2]
            assert m and all(m)==bool(r["correct"][arm])
            if arm not in ("no_edit","zero14"):
                assert math.isclose(r["dose"][arm],r["dose"]["entity14"],rel_tol=3e-6,abs_tol=1e-7)
            by[r["attr"]]+=r["correct"][arm]
            cohort="cause" if r["attr"]=="Country" else "isolation"
            for baseline in ("no_edit","entity14"):
                gained=r["correct"][arm]>r["correct"][baseline]
                lost=r["correct"][arm]<r["correct"][baseline]
                changes[baseline+":"+cohort+":gains"]+=gained
                changes[baseline+":"+cohort+":losses"]+=lost
        assert by==report["summary"][arm]
        ans[arm]=dict(cause=by["Country"],isolation=sum(v for k,v in by.items() if k!="Country"),paired=changes,attributes=by)
    return ans
if __name__=="__main__":print(json.dumps(summarize(*(Path(s) for s in sys.argv[1:])),indent=2))
