"""Train-only cache reuse on seeded official TinyLlama RAVEL loader policy."""
import argparse,collections,hashlib,json,random,sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def verify(path,sha):
    raw=path.read_bytes(); assert hashlib.sha256(raw).hexdigest()==sha,path
    return raw
train=json.loads(verify(a.data/'tinyllama_city_train.json','8834d42f01b5140bf30a99c37c23f1e93d2408a28932b9f04268282b9ad9f3e1'))
pos=json.loads(verify(a.data/'tinyllama_city_prompt_to_entity_position.json','d7abd91087075debc010408106e6cca4e7148ad2bde4f76842de523e5b547567'))
verify(a.tokenizer/'tokenizer.json','bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e')
tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True,padding_side='left')
tok.pad_token=tok.eos_token
attributes=['Country','Continent','Latitude','Longitude','Language','Timezone']
text_keys={}; key_ids={}; key_masks={}; row_ids={}
minimum,lengths,srcpos,pads=48,collections.Counter(),collections.Counter(),collections.Counter()
def padded_rows(rows):
    todo=sorted({r['source_input'] for r in rows}-text_keys.keys())
    for i in range(0,len(todo),256):
        names=todo[i:i+256]
        batch=tok(names,padding='max_length',max_length=48,truncation=True,return_attention_mask=True)
        for name,ids,mask in zip(names,batch['input_ids'],batch['attention_mask']):
            assert len(ids)==len(mask)==48
            logical=[]; n=0
            for m in mask:
                n+=m
                logical.append(n-1 if m else 1) # native HF generation position formula
            source_key=(tuple(ids),tuple(mask),tuple(logical))
            text_keys[name]=source_key
    out=[]
    for r in rows:
        src=r['source_input']; marker=48+pos[r['source_split']]
        t=text_keys[src]
        assert 0<=marker<48 and t[1][marker],(r['source_split'],marker)
        if (src,marker) not in row_ids:
            row_ids[src,marker]=key_ids.setdefault((t,marker),len(key_ids))
        out.append(row_ids[src,marker])
    return out

def sample(seed,cause,iso,with_iso=True):
    r=random.Random(seed); nr=np.random.RandomState(seed)
    clean={}
    # Notebook preprocesses groups in input file insertion order and then
    # the trainer samples rows WITHOUT replacement per configured task.
    for k,group in train.items():
        if not k.endswith('-train'):continue
        copy=list(group);r.shuffle(copy)
        clean[k]=[q for q in copy if q['label']!=q['inv_label']
                  and q['split'] in pos and q['source_split'] in pos]
    out=[]
    for attr in attributes if with_iso else attributes[:1]:
        group=clean[attr+'-train'];n=min(len(group),iso if attr!='Country' else cause)
        population=min(len(group),cause)
        assert n<=population
        out.extend(group[i] for i in nr.choice(population,size=n,replace=False))
    return out

def audit(rows,b,epochs,seed,shuffle=True):
    idx=padded_rows(rows)
    raw_texts=collections.Counter(r['source_input'] for r in rows)
    tuple_groups=collections.defaultdict(set); text_to_loc=collections.defaultdict(set)
    signatures=set()
    for r,k in zip(rows,idx):
        raw=r['source_input'];t=text_keys[raw];hook=48+pos[r['source_split']]
        tuple_groups[t].add(hook);text_to_loc[raw].add(hook);signatures.add(t)
    epochs_out=[]; ordered=collections.OrderedDict(); ever_batches=set(); seen=set(); capped=collections.OrderedDict()
    loader=DataLoader(range(len(rows)),batch_size=b,drop_last=True,shuffle=shuffle,num_workers=0,
                      generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        count=collections.Counter()
        for ix in loader:
            ordered_key=tuple(idx[i] for i in ix.tolist())
            count['batches']+=1;count['rows']+=len(ordered_key)
            count['ordered_batch_unlimited_hits']+=ordered_key in ever_batches
            ever_batches.add(ordered_key)
            count['ordered_batch_lru8_hits']+=ordered_key in ordered
            ordered[ordered_key]=None;ordered.move_to_end(ordered_key)
            if len(ordered)>8:ordered.popitem(last=False)
            already=[k in seen for k in ordered_key]
            count['row_hits_available_before_batch']+=sum(already)
            count['all_rows_available_before_batch']+=all(already)
            for k in ordered_key:
                count['row_unlimited_hits_including_inbatch_duplicates']+=k in seen
                count['row_lru_8b_hits_including_inbatch_duplicates']+=k in capped
                capped[k]=None;capped.move_to_end(k)
                if len(capped)>8*b:capped.popitem(last=False)
                seen.add(k)
        epochs_out.append(dict(count))
    return dict(rows_sampled=len(rows),unique_exact_donors=len(set(idx)),unique_source_texts=len(raw_texts),
                unique_padded_source_without_hook=len(signatures),
                raw_texts_with_multiple_hooks=sum(len(v)>1 for v in text_to_loc.values()),
                padded_source_signatures_with_multiple_hooks=sum(len(v)>1 for v in tuple_groups.values()),
                exact_donors_seen=len(seen),epochs=epochs_out)

res={'scope':'official original TinyLlama RAVEL public train only, seeded sampler-policy replay (not training-job trace)',
     'batch_key':'ordered rows of exact padded source IDs, masks, logical position IDs and physical layer-14 hook',
     'model_scope':'frozen pinned TinyLlama layer-14 BF16; no weights loaded, no numerics claimed for repacking',
     'torch':torch.__version__,'epochs':3,'runs':{}}
for seed in (585,586,587):
    for name,cause,iso,b,with_iso in (
      ('das-128',128,0,4,False),('das-512',512,0,16,False),
      ('mdas-64-16',64,16,4,True),('mdas-512-128',512,128,16,True),
      ('mdas-2000-400',2000,400,16,True),('mdas-official',20000,4000,16,True)):
        rows=sample(seed,cause,iso,with_iso)
        info=audit(rows,b,3,seed)
        res['runs'][f'{name}:{seed}']={'cause_quota':cause,'each_iso_quota':iso,'batch_size':b,**info}
        if seed==585:print(name, info['rows_sampled'],info['unique_exact_donors'],info['epochs'],flush=True)
a.output.write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
