"""Same-shape real BF16 per-donor packing parity on frozen public train rows."""
import argparse,hashlib,json,random,sys,time
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
import pyvene as pv
from transformers import AutoModelForCausalLM,AutoTokenizer
from datasets import Dataset,disable_progress_bar

p=argparse.ArgumentParser()
p.add_argument('--ravel',type=Path,required=True)
p.add_argument('--data',type=Path,required=True)
p.add_argument('--model',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--repeats',type=int,default=2,choices=(2,3,4))
a=p.parse_args()
sys.path.insert(0,str(a.ravel.resolve()/'src'))
from utils.dataset_utils import get_multitask_dataloader
from utils.metric_utils import compute_cross_entropy_loss
from utils.intervention_utils import get_intervention_config
from methods.distributed_alignment_search import LowRankRotatedSpaceIntervention

torch.set_num_threads(1);torch.set_num_interop_threads(1); disable_progress_bar()
random.seed(585);np.random.seed(585);torch.manual_seed(585)
def pinned_json(name, digest):
    raw=(a.data/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digest
    return json.loads(raw)
train=pinned_json('tinyllama_city_train.json','8834d42f01b5140bf30a99c37c23f1e93d2408a28932b9f04268282b9ad9f3e1')
positions=pinned_json('tinyllama_city_prompt_to_entity_position.json','d7abd91087075debc010408106e6cca4e7148ad2bde4f76842de523e5b547567')
def take(attr,n):
    seen={}
    for r in train[attr+'-train']:
        if r['label']!=r['inv_label'] and r['split'] in positions and r['source_split'] in positions:
            seen.setdefault((r['input'],r['source_input']),r)
            if len(seen)==n:return list(seen.values())
    raise ValueError(attr)
country=take('Country',4);lang=take('Language',2);cont=take('Continent',2)
panel_rows=[country[:2]+lang[:1]+cont[:1],country[2:]+lang[1:]+cont[1:]]
with (a.model/'model.safetensors').open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()=='37c9d8d6854b0df312f1a5e688ef9d3ff729081f42d37b892fd95a45df12230c'
tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side='left')
tok.pad_token=tok.eos_token
m=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,
    device_map={'':'cpu'},low_cpu_mem_usage=True,use_safetensors=True).eval()
# Match intervention initialization and shared batch preparation.
random.seed(585);np.random.seed(585);torch.manual_seed(585)
x=pv.IntervenableModel(get_intervention_config(type(m),'block_output',14,LowRankRotatedSpaceIntervention,intervention_dimension=8),m)
x.set_device(m.device);x.disable_model_gradients()

def packed(rows):
    ds=Dataset.from_list([{**r,'label':'0'+r['label'],'inv_label':'0'+r['inv_label']} for r in rows])
    return next(iter(get_multitask_dataloader(ds,tok,batch_size=4,prompt_max_length=48,
        output_max_length=6,cause_tasks={r['split'] for r in country},first_n=3)))
panels=[packed(rows) for rows in panel_rows]

def rowid(i):
    panel,j=divmod(i,4)
    b=panels[panel]
    return hashlib.sha256(json.dumps((b['input'][j],b['source_input'][j]),ensure_ascii=False).encode()).hexdigest()

def merge(ids,k):
    return torch.stack([panels[i//4][k][i%4] for i in ids])

def logical(ids,mask):
    return m.prepare_inputs_for_generation(input_ids=ids,attention_mask=mask)['position_ids']

def inputs_for(donor_ids,base_ids):
    source={k:merge(donor_ids,'source_'+k) for k in ('input_ids','attention_mask')}
    source['position_ids']=logical(source['input_ids'],source['attention_mask'])
    raw={k:merge(base_ids,k) for k in ('input_ids','attention_mask')}
    labels=merge(base_ids,'labels')[:,:3]
    ids=torch.cat([raw['input_ids'],labels.masked_fill(labels<0,tok.pad_token_id)],dim=-1)
    mask=(ids!=tok.pad_token_id).to(raw['attention_mask'].dtype)
    base={'input_ids':ids,'attention_mask':mask,'position_ids':logical(ids,mask)}
    sp=[48+positions[panels[i//4]['source_split'][i%4]] for i in donor_ids]
    bp=[48+positions[panels[i//4]['split'][i%4]] for i in base_ids]
    return source,raw,base,labels,sp,bp

layer=m.model.layers[14]
def capture(source,sp):
    assert source['input_ids'].shape==(4,48)
    out=[]
    def keep(_,__,value):
        v=value[0] if isinstance(value,tuple) else value
        out.append(v[torch.arange(4),sp].unsqueeze(1).detach().clone())
    handle=layer.register_forward_hook(keep)
    try:
        with torch.no_grad():m.model(**source,use_cache=False)
    finally:handle.remove()
    assert len(out)==1
    return out[0]
def key(source,sp,j):
    assert source['input_ids'].shape==(4,48)
    return (sp[j],tuple((k,str(v.dtype),v[j].contiguous().numpy().tobytes()) for k,v in sorted(source.items())))
store={};t0=time.monotonic()
for ids in ([0,1,2,3],[4,5,6,7]):
    source,_,_,_,sp,_=inputs_for(ids,ids)
    for j,val in enumerate(capture(source,sp)):
        k=key(source,sp,j)
        if k in store:assert torch.equal(store[k],val)
        store[k]=val
capture_seconds=time.monotonic()-t0
results={}
pms=[p for p in x.parameters() if p.requires_grad]
for name,donor_ids,base_ids in (('mixed',[7,0,4,2],[7,0,4,2]),('duplicate',[6,1,6,0],[2,1,6,0])):
    source,raw,base,y,sp,bp=inputs_for(donor_ids,base_ids)
    used=torch.stack([store[key(source,sp,j)] for j in range(4)])
    fresh=capture(source,sp)
    right=[[[i] for i in bp]]
    ordinary_locs={'sources->base':([[[i] for i in sp]],right)}
    cached_locs={'sources->base':(None,right)}
    def one(kind):
        if kind is None:
            out=x(base,[source],ordinary_locs)[1].logits
        else:
            out=x(base,unit_locations=cached_locs,source_representations={x.sorted_keys[0]:kind})[1].logits
        loss=compute_cross_entropy_loss(out.float(),y,tok.pad_token_id,next_n_tokens=3)
        grads=torch.autograd.grad(loss,pms)
        return out.detach(),[v.detach() for v in grads],float(loss.detach())
    l,g,z=one(None);r,h,w=one(used);f,k,v=one(fresh)
    mx=lambda u,v:float((u.float()-v.float()).abs().max())
    out={'donor_order':donor_ids,'base_order':base_ids,'donor_row_hashes':list(map(rowid,donor_ids)),
         'base_row_hashes':list(map(rowid,base_ids)),'source_positions':sp,'base_positions':bp,
         'captured_donor_delta':mx(used,fresh),'row_cache_logit_delta':mx(l,r),
         'row_cache_gradient_delta':max(mx(i,j) for i,j in zip(g,h)),'row_cache_loss_delta':abs(z-w),
         'fresh_batch_logit_delta':mx(l,f),'fresh_batch_gradient_delta':max(mx(i,j) for i,j in zip(g,k)),
         'fresh_batch_loss_delta':abs(z-v)}
    if name=='mixed':
        with torch.no_grad():
            flags=dict(max_new_tokens=2,do_sample=False,pad_token_id=tok.pad_token_id,
                       output_original_output=False,intervene_on_prompt=True)
            gg0=x.generate(raw,[source],ordinary_locs,**flags)[1]
            gg1=x.generate(raw,unit_locations=cached_locs,source_representations={x.sorted_keys[0]:used},**flags)[1]
        out['greedy_ids_equal']=torch.equal(gg0,gg1)
    results[name]=out
    print(name,json.dumps(out,sort_keys=True),flush=True)
    del l,g,r,h,f,k
receipt=dict(scope='BF16 real TinyLlama engineering parity only; no optimizer update or metric',
    seed=585,threads=1,batch_size=4,prompt_length=48,layer=14,rank=8,
    store_rows=len(store),capture_two_batches_seconds=capture_seconds,cases=results,
    smaller_batch_reuse=False)
a.output.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
