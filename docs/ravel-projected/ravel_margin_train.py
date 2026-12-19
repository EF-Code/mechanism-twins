"""Eight-update, native-vs-margin MDAS training-stream diagnostic. No eval split."""
import argparse, hashlib, json, random, sys, subprocess, time, gc
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    for k in ('ravel','model','data','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    pin='e421fc9e132b3613b1d0020f856d539217fb30ca'
    assert subprocess.check_output(['git','-C',str(a.ravel),'rev-parse','HEAD'],text=True).strip()==pin
    sys.path.insert(0,str(a.ravel/'src'))
    import numpy as np
    import torch
    from datasets import Dataset,disable_progress_bar
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import pyvene as pv
    from utils.dataset_utils import get_multitask_dataloader,get_label_offset
    from utils.intervention_utils import train_intervention_step,get_intervention_config
    from utils.metric_utils import compute_cross_entropy_loss
    from methods.distributed_alignment_search import LowRankRotatedSpaceIntervention
    from margin_objective_toy import top_competitor_margin,cause_loss,isolation_cost
    torch.set_num_threads(1);torch.set_num_interop_threads(1);disable_progress_bar()
    def load(name,digest):
        raw=(a.data/f'tinyllama_city_{name}.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        return json.loads(raw)
    rows=load('train','8834d42f01b5140bf30a99c37c23f1e93d2408a28932b9f04268282b9ad9f3e1')
    pos=load('prompt_to_entity_position','d7abd91087075debc010408106e6cca4e7148ad2bde4f76842de523e5b547567')
    loc={k:dict(inv_position=[48+v],max_input_length=48) for k,v in pos.items()}
    def h(x,y):return hashlib.sha256(json.dumps((x,y),ensure_ascii=False).encode()).hexdigest()
    def take(k,n):
        unique={}
        for r in rows[k+'-train']:
            if r['label']!=r['inv_label'] and {r['split'],r['source_split']}<=pos.keys():
                unique.setdefault((r['input'],r['source_input']),r)
            if len(unique)==n:break
        assert len(unique)==n
        return list(unique.values())
    cats=('Country','Language','Continent')
    fit={}; probes={}; prompt_seen=set()
    for k in cats:
        n=16 if k=='Country' else 8
        fit[k]=take(k,260+n)[260:]
        prompt_seen.update(r[z] for r in fit[k] for z in ('input','source_input'))
    for k in cats:
        candidates=take(k,400)[320:]
        chosen=[]
        for r in candidates:
            ps={r['input'],r['source_input']}
            if len(ps)!=2 or ps&prompt_seen:continue
            chosen.append(r);prompt_seen.update(ps)
            if len(chosen)==(2 if k=='Country' else 1):break
        assert len(chosen)==(2 if k=='Country' else 1)
        probes[k]=chosen
    a.out.mkdir(parents=True,exist_ok=True)
    serialize=lambda sets:{k:[h(r['input'],r['source_input']) for r in group] for k,group in sets.items()}
    manifest=dict(seed=585,steps=8,rank=8,layer=14,fit_offset=260,probe_scan_start=320,
          train=serialize(fit),train_probe=serialize(probes),cache=False,categories=cats)
    with (a.out/'manifest.json').open('x') as f:json.dump(manifest,f,indent=2)
    if a.prepare_only:
        print(json.dumps(manifest));return
    with (a.model/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='37c9d8d6854b0df312f1a5e688ef9d3ff729081f42d37b892fd95a45df12230c'
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side='left')
    tok.pad_token=tok.eos_token
    assert get_label_offset(tok)==3
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,
                device_map={'':'cpu'},low_cpu_mem_usage=True,use_safetensors=True).eval()
    prompts={r['split'] for group in (fit['Country'],probes['Country']) for r in group}
    def tokenize(group):
        ds=Dataset.from_list([{**r,'label':'0'+r['label'],'inv_label':'0'+r['inv_label']} for r in group])
        return next(iter(get_multitask_dataloader(ds,tok,batch_size=len(group),cause_tasks=prompts,
              prompt_max_length=48,output_max_length=6,first_n=3)))
    def label_batch(b):
        y=b['labels'][:,:3]
        valid=(y>=0)&(y!=tok.pad_token_id)
        source=torch.tensor([s in prompts for s in b['split']],dtype=torch.bool)
        assert source.sum()==2 and valid[:,0].all()
        return y,valid,source
    def original(b,y,subset):
        ids=torch.cat((b['input_ids'][subset],y[subset].masked_fill(y[subset]<0,tok.pad_token_id)),dim=-1)
        mask=(ids!=tok.pad_token_id).to(b['attention_mask'].dtype)
        positions=model.prepare_inputs_for_generation(input_ids=ids,attention_mask=mask)['position_ids']
        with torch.no_grad():
            return model(input_ids=ids,attention_mask=mask,position_ids=positions,use_cache=False).logits[:,-4:-1,:]
    def token_ce(x,y,valid):
        return torch.nn.functional.cross_entropy(x.float().reshape(-1,x.shape[-1]),
              y.masked_fill(~valid,-100).reshape(-1),reduction='none').reshape_as(y)
    def measure(x,b):
        y,valid,source=label_batch(b)
        with torch.no_grad():
            edited=train_intervention_step(x,b,loc,tok.pad_token_id).logits[:,-4:-1,:]
        native=original(b,y,torch.ones_like(source))
        per=[]
        for i,(base,donor) in enumerate(zip(b['input'],b['source_input'],strict=True)):
            o={}
            for k,z in [('native',native),('edited',edited)]:
                yy=y[i:i+1];vv=valid[i:i+1];xx=z[i:i+1]
                o[k]=dict(ce=float(token_ce(xx,yy,vv).sum()/vv.sum()),
                          margin=float(top_competitor_margin(xx[:,0,:],yy[:,0])[0]),
                          top1=bool(xx[0,0].argmax()==yy[0,0]))
            per.append(dict(pair=h(base,donor),cause=bool(source[i]),**o))
        return per
    collected={}
    for arm in ('mdas','margin'):
        random.seed(585);np.random.seed(585);torch.manual_seed(585)
        cfg=get_intervention_config(type(model),'block_output',14,LowRankRotatedSpaceIntervention,
                                    intervention_dimension=8)
        x=pv.IntervenableModel(cfg,model);x.set_device(model.device);x.disable_model_gradients()
        layers=[v[0] if isinstance(v,(tuple,list)) else v for v in x.interventions.values()]
        params=[v for layer in layers for v in layer.rotate_layer.parameters()]
        optim=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
        probe=tokenize([r for k in cats for r in probes[k]])
        probes_by_step={0:measure(x,probe)}
        trace=[]
        start=time.monotonic()
        for step in range(8):
            s=time.monotonic()
            b=tokenize(fit['Country'][2*step:2*step+2]+[fit[k][step] for k in cats[1:]])
            y,valid,source=label_batch(b)
            f=train_intervention_step(x,b,loc,tok.pad_token_id).logits
            if arm=='mdas':
                loss=compute_cross_entropy_loss(f,y,tok.pad_token_id,next_n_tokens=3)
            else:
                xx=f[:,-4:-1]
                n=valid.sum()
                ordinary=token_ce(xx,y,valid)
                mask=valid.clone();mask[source,0]=False
                original_iso=original(b,y,~source)
                loss=(ordinary[mask].sum()/n
                     +source.sum()/n*cause_loss(xx[source,0],y[source,0])
                     +(~source).sum()/n*isolation_cost(xx[~source,0],original_iso[:,0],y[~source,0]))
            assert torch.isfinite(loss)
            loss.backward();optim.step();optim.zero_grad(set_to_none=True)
            trace.append(dict(step=step+1,loss=float(loss.detach()),seconds=time.monotonic()-s,
                      ordered=[h(x,y) for x,y in zip(b['input'],b['source_input'],strict=True)]))
            del f,b,loss
            with (a.out/f'{arm}-steps.json').open('w') as q:json.dump(trace,q,indent=2)
            if step+1 in (4,8):
                probes_by_step[step+1]=measure(x,probe)
                with (a.out/f'{arm}-probe-{step+1}.json').open('x') as q:
                    json.dump(dict(probe=probes_by_step,step_trace=trace,wall_seconds=time.monotonic()-start),q,indent=2)
                dest=a.out/f'{arm}-step-{step+1}.pt'
                torch.save(dict(intervention=[v.state_dict() for v in layers],optimizer=optim.state_dict(),
                    manifest=manifest,step=step+1,torch_rng=torch.get_rng_state()),dest.with_suffix('.partial'))
                dest.with_suffix('.partial').replace(dest)
                print('verified checkpoint',arm,step+1,flush=True)
        collected[arm]=dict(probe=probes_by_step,trace=trace,wall_seconds=time.monotonic()-start)
        del x,layers,params,optim
        gc.collect()
    assert [r['ordered'] for r in collected['mdas']['trace']]==[r['ordered'] for r in collected['margin']['trace']]
    assert collected['mdas']['probe'][0]==collected['margin']['probe'][0]
    with (a.out/'result.json').open('x') as q:json.dump(dict(manifest=manifest,arms=collected),q,indent=2,allow_nan=False)
    print('Matched eight-update train-stream diagnostic complete; no validation/test read.')
if __name__=='__main__':main()
