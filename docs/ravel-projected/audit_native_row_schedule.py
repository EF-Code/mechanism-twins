"""No-weight exact-key dry pass: eight naturally shuffled stratified steps."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from datasets import Dataset,disable_progress_bar
from transformers import AutoTokenizer,LlamaConfig,LlamaForCausalLM
from row_donor_lru import FrozenDonorRowLRU

def main():
    p=argparse.ArgumentParser()
    for k in ('ravel','model','data','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.ravel/'src'))
    from utils.dataset_utils import get_multitask_dataloader,get_label_offset
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(585)
    disable_progress_bar()
    rng=np.random.default_rng(585)
    def load(name,digest):
        b=(a.data/('tinyllama_city_'+name+'.json')).read_bytes()
        assert hashlib.sha256(b).hexdigest()==digest
        return json.loads(b)
    train=load('train','8834d42f01b5140bf30a99c37c23f1e93d2408a28932b9f04268282b9ad9f3e1')
    positions=load('prompt_to_entity_position','d7abd91087075debc010408106e6cca4e7148ad2bde4f76842de523e5b547567')
    def take(attr,n):
        chosen={}
        for r in train[attr+'-train']:
            if r['label']==r['inv_label'] or r['split'] not in positions or r['source_split'] not in positions:
                continue
            chosen.setdefault((r['input'],r['source_input']),r)
            if len(chosen)==n:break
        assert len(chosen)==n
        rows=list(chosen.values())
        return [rows[i] for i in rng.permutation(n)]
    c,lang,cont=take('Country',16),take('Language',8),take('Continent',8)
    cause={r['split'] for r in c}
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side='left')
    tok.pad_token=tok.eos_token
    assert get_label_offset(tok)==3
    # Runtime path of the original model's position-ID preparation; only tiny random weights,
    # never load TinyLlama or execute a neural forward pass.
    empty=LlamaForCausalLM(LlamaConfig(vocab_size=8,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2)).eval()
    scopes={n:FrozenDonorRowLRU(torch,signature='dry-only',batch_size=4,prompt_width=48,
        hidden_size=1,dtype=torch.bfloat16,capacity=n) for n in (16,3000)}
    states={n:[] for n in scopes}
    seen=set()
    for i in range(8):
        selected=c[2*i:2*i+2]+[lang[i],cont[i]]
        b=next(iter(get_multitask_dataloader(Dataset.from_list([
            {**r,'label':'0'+r['label'],'inv_label':'0'+r['inv_label']} for r in selected]),
             tok,batch_size=4,prompt_max_length=48,output_max_length=6,cause_tasks=cause,first_n=3)))
        pairs=[hashlib.sha256(json.dumps((x,y),ensure_ascii=False).encode()).hexdigest()
               for x,y in zip(b['input'],b['source_input'],strict=True)]
        assert len(set(pairs))==4 and not seen.intersection(pairs)
        seen.update(pairs)
        source={k:b['source_'+k] for k in ('input_ids','attention_mask')}
        source['position_ids']=empty.prepare_inputs_for_generation(**source)['position_ids']
        sites=[48+positions[k] for k in b['source_split']]
        for n,cache in scopes.items():
            try:
                _,status=cache.acquire(source,sites,signature='dry-only',
                    capture=lambda inputs,hooks: torch.zeros((4,1,1),dtype=torch.bfloat16))
            except ValueError as exc:
                status={'mode':'native_only','reason':str(exc),'hits':0,'captures':0}
            states[n].append(dict(step=i+1,ordered_pairs=pairs,sites=sites,**status))
    totals={n:{'row_hits':sum(s['hits'] for s in xs),
               'all_hit_batches':sum(s['mode']=='all_hit' for s in xs),
               'partially_hit_batches':sum(s['mode']=='whole_batch_miss' and s['hits']>0 for s in xs),
               'whole_batch_misses':sum(s['mode']=='whole_batch_miss' for s in xs),
               'out_of_scope_batches':sum(s['mode']=='native_only' for s in xs)} for n,xs in states.items()}
    obj=dict(scope='dry exact keys; stub captures, no forward/optimizer/timing/validation',
             seed=585,batches=8,rows=32,repeat_pairs=False,totals=totals,states=states)
    with a.out.open('x') as f:json.dump(obj,f,indent=2)
    print(json.dumps(totals,sort_keys=True))
if __name__=='__main__':main()
