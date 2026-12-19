"""Frozen TinyLlama donor-cache parity on the four official first-update rows."""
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
cause=take('Country',2)
rows=cause+take('Language',1)+take('Continent',1)
row_hashes=[hashlib.sha256(json.dumps((r['input'],r['source_input']),ensure_ascii=False).encode()).hexdigest() for r in rows]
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
ds=Dataset.from_list([{**r,'label':'0'+r['label'],'inv_label':'0'+r['inv_label']} for r in rows])
batch=next(iter(get_multitask_dataloader(ds,tok,batch_size=4,prompt_max_length=48,output_max_length=6,
    cause_tasks={r['split'] for r in cause},first_n=3)))
labels=batch['labels'][:,:3]
base_raw={k:batch[k] for k in ('input_ids','attention_mask')}
def pos(ids,mask):return m.prepare_inputs_for_generation(input_ids=ids,attention_mask=mask)['position_ids']
source={k:batch['source_'+k] for k in ('input_ids','attention_mask')}
source['position_ids']=pos(source['input_ids'],source['attention_mask'])
unmasked=labels.masked_fill(labels<0,tok.pad_token_id)
ids=torch.cat([batch['input_ids'],unmasked],dim=-1)
mask=(ids!=tok.pad_token_id).to(batch['attention_mask'].dtype)
base={'input_ids':ids,'attention_mask':mask,'position_ids':pos(ids,mask)}
sp=[48+positions[k] for k in batch['source_split']]
bp=[48+positions[k] for k in batch['split']]
loc={'sources->base':([[ [i] for i in sp ]],[[ [i] for i in bp ]])}
cachedloc={'sources->base':(None,[[[i] for i in bp]])}
pms=[p for p in x.parameters() if p.requires_grad]
def capture():
    results=[]
    def gather(_,__,out):
        h=out[0] if isinstance(out,tuple) else out
        results.append(h[torch.arange(4),sp].unsqueeze(1).detach())
    handle=m.model.layers[14].register_forward_hook(gather)
    try:
        with torch.no_grad():m.model(**source,use_cache=False)
    finally:handle.remove()
    assert len(results)==1
    return {x.sorted_keys[0]:results[0]}
t0=time.perf_counter()
cache=capture()
setup=time.perf_counter()-t0
def fn(cached,backward=True):
    if not cached:
        out=x(base,[source],loc)[1]
    else:
        out=x(base,unit_locations=cachedloc,source_representations=dict(cache))[1]
    loss=compute_cross_entropy_loss(out.logits.float(),labels,tok.pad_token_id,next_n_tokens=3)
    assert torch.isfinite(loss)
    grads=torch.autograd.grad(loss,pms) if backward else []
    return out.logits.detach(),[z.detach() for z in grads],float(loss.detach())

def gen(cached):
    args=dict(max_new_tokens=3,do_sample=False,pad_token_id=tok.pad_token_id,
              output_original_output=False,intervene_on_prompt=True)
    with torch.no_grad():
        if not cached:return x.generate(base_raw,[source],loc,**args)[1]
        return x.generate(base_raw,unit_locations=cachedloc,source_representations=dict(cache),**args)[1]
timings={k:[] for k in ('ordinary_train_seconds','cached_train_seconds')}
deltas=[]
for i in range(a.repeats):
    get={}
    for mode in (False,True) if i%2==0 else (True,False):
        t0=time.perf_counter();get[mode]=fn(mode);dt=time.perf_counter()-t0
        timings['cached_train_seconds' if mode else 'ordinary_train_seconds'].append(dt)
    l,g,ll=get[False];r,h,rr=get[True]
    deltas.append({'logit_error':float((l-r).abs().max()),'gradient_error':max(float((x-y).abs().max()) for x,y in zip(g,h)),
                   'loss_difference':abs(ll-rr)})
    print(i,timings,deltas[-1],flush=True)
    del get,l,g,r,h
with torch.no_grad():
    g0=gen(False);g1=gen(True)
result={'scope':'One official RAVEL training batch; BF16 true-model engineering parity; no score',
    'row_hashes_in_selection_order':row_hashes,'source_positions':sp,'base_positions':bp,
    'layer':14,'rank':8,'cache_capture_seconds':setup,'cache_shape':list(next(iter(cache.values())).shape),
    'timing':timings,'parity':deltas,'greedy_ids_equal':torch.equal(g0,g1),
    'device':'cpu','threads':1,'seed':585}
a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps(result,sort_keys=True))
