"""CPU no-op and whole-residual zero-training controls; not a benchmark score."""
import argparse,json,sys,tarfile
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('assets',type=Path)
p.add_argument('--rows-per-attribute',type=int,default=2,choices=range(1,9))
p.add_argument('--model-dir',type=Path,help='Optional local model/tokenizer directory')
p.add_argument('--threads',type=int,choices=(1,2),default=2)
p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
p.add_argument('--oracle-only',action='store_true',help='Check official scoring on gold labels without model generation')
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
root=a.assets.resolve()
sys.path.insert(0,str(root/'original/src'))
import torch
from datasets import Dataset,disable_progress_bar
from transformers import AutoTokenizer,LlamaForCausalLM
from utils.dataset_utils import get_dataloader,get_label_offset
from utils.metric_utils import compute_metrics,compute_disentangle_score

torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
disable_progress_bar()
data=json.loads((root/'context.json').read_text())
positions=json.loads((root/'positions.json').read_text())
with tarfile.open(root/'original/data.tgz') as f:
    attrs=json.load(f.extractfile('data/ravel_city_attribute_to_prompts.json'))
selected={}
for attr,templates in attrs.items():
    keys=sorted(t+'-test' for t in templates if t+'-test' in data)
    assert keys,attr
    selected[attr]=next((k,[row for row in data[k] if row['label']!=row['inv_label']
                     and row['split'] in positions and row['source_split'] in positions][:a.rows_per_attribute])
                     for k in keys if sum(row['label']!=row['inv_label'] and row['split'] in positions
                      and row['source_split'] in positions for row in data[k])>=a.rows_per_attribute)
model_dir=a.model_dir.resolve() if a.model_dir else root/'model'
tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
tok.pad_token=tok.eos_token;tok.padding_side='left'
assert get_label_offset(tok)==3
if a.oracle_only:
    logs={name:{} for name in ('gold_base','gold_source')}
    for attr,(key,rows) in selected.items():
        ds=Dataset.from_list([{**row,'label':'0'+row['label'],'inv_label':'0'+row['inv_label']} for row in rows])
        batch=next(iter(get_dataloader(ds,tok,len(ds),48,6,first_n=3,shuffle=False)))
        ri=torch.arange(len(ds)); b=torch.tensor([48+positions[row['split']] for row in rows])
        s=torch.tensor([48+positions[row['source_split']] for row in rows])
        assert batch['attention_mask'][ri,b].all() and batch['source_attention_mask'][ri,s].all()
        for name,k in (('gold_base','base_labels'),('gold_source','labels')):
            logs[name][key]={'metrics':{kk:compute_metrics([batch[k]],[batch[kk]],tok.pad_token_id,last_n_tokens=3) for kk in ('base_labels','labels')},'rows':len(rows)}
            assert logs[name][key]['metrics'][k]['accuracy']==1
    iso={attr:[key] for attr,(key,_) in selected.items() if attr!='Country'}
    cause={'Country':[selected['Country'][0]]}
    result={'scope':'original TinyLlama context scorer oracle; no model loaded or generated',
            'target':'Country','selected':{attr:{'template_key':key,'rows':len(rows)} for attr,(key,rows) in selected.items()},
            'results':{name:{'macro':compute_disentangle_score(log,iso,cause),'by_template':log} for name,log in logs.items()}}
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v['macro'] for k,v in result['results'].items()}))
    sys.exit(0)
if a.device=='cuda' and not torch.cuda.is_available():
    p.error('CUDA not available')
model=LlamaForCausalLM.from_pretrained(model_dir,local_files_only=True,dtype=torch.bfloat16,
                                      low_cpu_mem_usage=True,device_map={'':a.device},
                                      use_safetensors=True).eval()
layer=model.model.layers[14]
logs={'no_op':{},'full_residual':{}}
with torch.inference_mode():
    for attr,(key,rows) in selected.items():
        ds=Dataset.from_list([{**row,'label':'0'+row['label'],'inv_label':'0'+row['inv_label']} for row in rows])
        batches=get_dataloader(ds,tok,len(ds),48,6,first_n=3,shuffle=False)
        batch=next(iter(batches)); batch={k:v.to(a.device) if torch.is_tensor(v) else v for k,v in batch.items()}
        row_idx=torch.arange(len(ds),device=a.device)
        b=torch.tensor([48+positions[row['split']] for row in rows],device=a.device)
        s=torch.tensor([48+positions[row['source_split']] for row in rows],device=a.device)
        assert batch['attention_mask'][row_idx,b].all() and batch['source_attention_mask'][row_idx,s].all()
        gen={'input_ids':batch['input_ids'],'attention_mask':batch['attention_mask'],
             'max_new_tokens':3,'do_sample':False,'pad_token_id':tok.pad_token_id}
        base=model.generate(**gen)
        assert base.shape[1]==51, "unexpected early EOS shortens the official output window"
        state=[]
        def save(_, __, output):
            h=output[0] if isinstance(output,tuple) else output
            state.append(h[row_idx,s].clone())
        handle=layer.register_forward_hook(save)
        try:
            mask=batch['source_attention_mask']
            pi=mask.long().cumsum(-1)-1;pi.masked_fill_(mask==0,1)
            model(input_ids=batch['source_input_ids'],attention_mask=mask,position_ids=pi,use_cache=False)
        finally:
            handle.remove()
        assert len(state)==1
        hits=[]
        def set_state(_, __, output):
            h=output[0] if isinstance(output,tuple) else output
            if h.shape[1]!=48:return output
            hits.append(1)
            h=h.clone();h[row_idx,b]=state[0]
            return (h,*output[1:]) if isinstance(output,tuple) else h
        handle=layer.register_forward_hook(set_state)
        try: full=model.generate(**gen)
        finally: handle.remove()
        assert hits==[1] and full.shape[1]==51
        for name,out in (('no_op',base),('full_residual',full)):
            logs[name][key]={'metrics':{k:compute_metrics([out],[batch[k]],tok.pad_token_id,last_n_tokens=3) for k in ('base_labels','labels')},'rows':len(rows)}
        print(attr,logs['no_op'][key],logs['full_residual'][key],flush=True)
iso={attr:[key] for attr,(key,_) in selected.items() if attr!='Country'}
cause={'Country':[selected['Country'][0]]}
result={'scope':'original TinyLlama context smoke; two zero-training controls; not MIB',
        'target':'Country','layer':14,'selected':{attr:{'template_key':key,'rows':len(rows)} for attr,(key,rows) in selected.items()},
        'results':{name:{'macro':compute_disentangle_score(log,iso,cause),'by_template':log} for name,log in logs.items()}}
a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps({k:v['macro'] for k,v in result['results'].items()}))
