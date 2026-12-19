"""Verify MIB public parquet and compute oracle cause/isolate target counts."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
import pyarrow.parquet as parquet

p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('city_catalog',type=Path)
a=p.parse_args()
catalog=json.loads(a.city_catalog.read_text())
hashes={'train':'62c054ff19848ed14255ed6af43a3ef4aea89a5b38cfbc1fe0e66a682167d5a8',
        'val':'5827591cb9460ec9ce3b21d4fd4676f344855aa16b26dd9f6389e638586082f3',
        'test':'b3e676b4ba2d7fec22cb3df07ebedf0e1f0640e658a9102d46dbfd3af4fb7fef'}
attrs=('Country','Continent','Language');sets={}; public={}
for s,expected in hashes.items():
    f=a.data/(s+'.parquet')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==expected
    rows=parquet.read_table(f).to_pylist()
    sets[s]=(set(r['entity'] for r in rows),set(r['template'] for r in rows))
    query=Counter(r['attribute'] for r in rows)
    cases={}
    for kind in ('attribute','wikipedia'):
        count=Counter()
        for r in rows:
            c=r[kind+'_counterfactual']
            q=r['attribute']
            assert q in attrs and isinstance(c,dict)
            count['base_raw_catalog_mismatch'] += any(r[x]!=catalog[r['entity']][x] for x in attrs)
            count['donor_raw_catalog_mismatch'] += any(c[x]!=catalog[c['entity']][x] for x in attrs)
            for target in attrs:
                base=catalog[r['entity']][q]
                final=catalog[c['entity']][target] if q==target else base
                count['cause_changed' if q==target and base!=final else 'cause_same' if q==target else 'isolate']+=1
        cases[kind]=dict(count)
    public[s]={'rows':len(rows),'entities':len(sets[s][0]),'templates':len(sets[s][1]),'query':dict(query),'cases':cases}
result={'public':public,'overlap':{u+'/'+v:{'entities':len(sets[u][0]&sets[v][0]),'templates':len(sets[u][1]&sets[v][1])}
                for u,v in (('train','val'),('train','test'),('val','test'))}}
print(json.dumps(result,indent=2,sort_keys=True))
