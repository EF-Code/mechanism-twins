"""Score-blind reservation of new public entity-val cases for future use."""
import argparse, hashlib, json, tarfile
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,required=True);p.add_argument('--ravel',type=Path,required=True)
p.add_argument('--strong',type=Path,required=True);p.add_argument('--prior',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
load=lambda x:json.loads(x.read_bytes())
def key(r):
    return hashlib.sha256(json.dumps((r['input'],r['source_input']),ensure_ascii=False).encode()).hexdigest()
def fields(rows,keys):
    return {r[k] for r in rows for k in keys}
sm=load(a.strong);prev=load(a.prior);old=load(a.data/'previous-ravel-smoke.json')['manifest']
old_val={h for m in (prev,old) for z in m['calibration'].values() for h in z}
fit_hash={h for m in (sm,prev) for h in m['cause']+[h for z in m['nuisance'].values() for h in z]}
tr=load(a.data/'tinyllama_city_train.json')
en=load(a.data/'tinyllama_city_entity_test.json')
ctx=load(a.data/'reference-context-audit.json')
pos=load(a.data/'tinyllama_city_prompt_to_entity_position.json')
fit=[r for rs in tr.values() for r in rs if key(r) in fit_hash]
assert {key(r) for r in fit}==fit_hash
previous=[r for x in (en,ctx) for k,rs in x.items() if k.endswith('-val') for r in rs if key(r) in old_val]
assert {key(r) for r in previous}==old_val
d=load(a.data/'reference-direct-smoke.json')['selected']
for v in d.values():
    previous.extend([r for r in ctx[v['template_key']] if r['label']!=r['inv_label']
                      and r['split'] in pos and r['source_split'] in pos][:v['rows']])
seen=fields(fit+previous,('input','source_input')); entities=fields(fit+previous,('entity','source_entity'))
old_templates=fields(previous,('split',))
old_donor_templates=fields(previous,('source_split',))
with tarfile.open(a.ravel/'data.tgz') as t:
    attr_to_prompts=json.load(t.extractfile('data/ravel_city_attribute_to_prompts.json'))
result={}
for attr in ('Country','Language','Continent'):
    chosen=[]
    for group,rows in en.items():
        if not group.endswith('-val') or group.removesuffix('-val') not in attr_to_prompts[attr] or group.removesuffix('-val') in old_templates:continue
        two=[];seen_new=set();entities_new=set()
        for r in rows:
            ps={r['input'],r['source_input']};es={r['entity'],r['source_entity']}
            if (r['label']==r['inv_label'] or not {r['split'],r['source_split']}<=pos.keys()
              or r['split'] in old_templates
              or ps&(seen|seen_new) or es&(entities|entities_new)):
                continue
            two.append(r);seen_new.update(ps);entities_new.update(es)
            if len(two)==2:break
        if len(two)<2:continue
        chosen.extend(dict(group=group,pair_sha256=key(r),entities=[r['entity'],r['source_entity']], donor_format_seen=r['source_split'] in old_donor_templates) for r in two)
        seen.update(seen_new);entities.update(entities_new)
        if len(chosen)==4:break
    assert len(chosen)>=2, attr
    result[attr]=chosen
with a.out.open('x') as f:
    json.dump(dict(scored=False,scope='Official entity-val; fresh base groups and exact both-role prompt and entity disjointness',
                   prior_seen_rows=len(previous),training_pairs=len(fit_hash),selected=result),f,indent=2)
print({attr:len(rows) for attr,rows in result.items()})
