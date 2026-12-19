"""Original RAVEL Country interchange: bounded three-arm calibration feasibility."""
import argparse
import gc
import hashlib
import json
import random
import re
import subprocess
import time
import sys
from pathlib import Path

def projected_objective(cause, isolation, parameters, torch):
    """Projection before AdamW, leaving the positive cause component intact."""
    params = list(parameters)
    a = torch.autograd.grad(cause, params, retain_graph=True, allow_unused=True)
    b = torch.autograd.grad(isolation, params, retain_graph=True, allow_unused=True)
    pairs = [(x.float(), y.float()) for x,y in zip(a,b) if x is not None and y is not None]
    if not pairs:
        raise ValueError("No shared gradient parameters")
    with torch.no_grad():
        dot = sum(torch.sum(x*y) for x,y in pairs)
        norm = sum(x.square().sum() for x,y in pairs)
        correction = (dot / norm.clamp_min(1e-12)).clamp(max=0.)
    return (1.-correction)*cause + isolation, float(correction)

def test_projection():
    import torch
    w=torch.tensor([0.,0.],requires_grad=True)
    for iso, want, expected_correction in [((-2.,3.),(1.,3.),-2.),((2.,3.),(3.,3.),0.)]:
        cause=w[0]
        loss, correction=projected_objective(cause, (w*torch.tensor(iso)).sum(), [w], torch)
        got,=torch.autograd.grad(loss,[w])
        torch.testing.assert_close(got,torch.tensor(want))
        assert correction==expected_correction
    print("Passed opposing and aligned gradient checks")

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--toy',action='store_true')
    p.add_argument('--reference-mode',action='store_true')
    p.add_argument('--strong-reference',action='store_true')
    p.add_argument('--prior-checkpoint',type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--ravel',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--data',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--steps',type=int,default=2,choices=[1,2,4,12,32])
    p.add_argument('--cap',type=int,default=2,choices=[1,2,4])
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--cache-donors',action='store_true')
    p.add_argument('--cache-profile',action='store_true')
    p.add_argument('--row-cache-capacity',type=int,default=0,help='Opt in to same-shape BF16 CPU donor-row reuse')
    p.add_argument('--row-cache-profile',action='store_true',help='Four-step engineering parity, no validation')
    p.add_argument('--training-curve',action='store_true', help='Measure fixed train probe only, never load val/test')
    p.add_argument('--arm', choices=['das','mdas','projected'], help='Replay one arm after a timeout')
    a=p.parse_args()
    if a.toy:
        test_projection()
        import torch
        from frozen_ravel_donor import test_key
        test_key(torch)
        return
    if not 0<=a.row_cache_capacity<=3000 or 0<a.row_cache_capacity<4:
        p.error('Row-cache capacity must be zero or 4..3000')
    if ((a.row_cache_capacity or a.row_cache_profile) and (a.cache_donors or a.cache_profile)):
        p.error('Choose one donor caching mode')
    if a.row_cache_profile and (not a.training_curve or a.steps!=4 or a.arm or a.row_cache_capacity):
        p.error('Row profile needs four train-only steps and owns arm/cache selection')
    if a.cache_profile and (not a.training_curve or a.steps!=4 or a.arm or a.cache_donors):
        p.error('Profile needs four train-only steps and owns arm/cache selection')
    if a.strong_reference and (a.steps!=32 or not a.training_curve or a.arm!='mdas' or a.cache_profile or a.cache_donors or a.row_cache_profile or a.row_cache_capacity or a.reference_mode):
        p.error('Strong reference requires 32 train-only unchanged MDAS updates')
    if (a.resume or a.prior_checkpoint) and not a.strong_reference:
        p.error('Checkpoint inputs require strong train-only reference')
    if a.reference_mode and (a.steps!=12 or a.cap!=2 or a.arm!='mdas' or a.cache_profile or a.cache_donors or a.row_cache_profile or a.row_cache_capacity or a.training_curve):
        p.error('Exact reference mode is 12 steps / cap 2 / MDAS / no cache')
    if not all((a.ravel,a.model,a.data,a.out)):
        p.error("ravel/model/data/out required")
    pin='e421fc9e132b3613b1d0020f856d539217fb30ca'
    if subprocess.check_output(['git','-C',str(a.ravel),'rev-parse','HEAD'],text=True).strip()!=pin:
        raise ValueError("Incorrect original RAVEL checkout")
    sys.path[:0]=[str(a.ravel/'src')]
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from utils.dataset_utils import get_multitask_dataloader
    from utils.metric_utils import compute_metrics,compute_cross_entropy_loss

    def seed():
        random.seed(585); np.random.seed(585); torch.manual_seed(585)
    seed()
    load=lambda stem: json.loads((a.data/f'tinyllama_city_{stem}.json').read_bytes())
    positions = {k:{'max_input_length':48, 'inv_position':[48+v]}
                 for k,v in load('prompt_to_entity_position').items()}
    policy=a.ravel/'data.tgz'
    import tarfile
    with tarfile.open(policy) as f:
        item,=[m for m in f.getmembers() if m.name.endswith('/ravel_city_attribute_to_prompts.json')]
        prompt_to_attr = {prompt:k for k, prompts in json.load(f.extractfile(item)).items()
                          for prompt in prompts}
    raw_train=load('train')
    def valid(row):
        return row['label']!=row['inv_label'] and row['split'] in positions and row['source_split'] in positions
    def decorate(row):
        return {**row,'label':'0'+row['label'],'inv_label':'0'+row['inv_label']}
    def key(r):
        return (r['input'],r['source_input'])
    def hash_key(r):
        return hashlib.sha256(json.dumps(key(r),ensure_ascii=False).encode()).hexdigest()
    def take(xs,n):
        rows={}
        for r in xs:
            if valid(r):
                rows.setdefault(key(r),r)
                if len(rows)==n:
                    return list(rows.values())
        raise ValueError(f"Not enough eligible unique rows ({len(rows)} < {n})")
    other = ['Language','Continent']
    off=160 if a.strong_reference else (96 if a.reference_mode else 0)
    cause=take(raw_train['Country-train'],off+2*a.steps)[off:]
    nuisance={k:take(raw_train[f'{k}-train'],off+a.steps)[off:] for k in other}
    cal={}
    if a.reference_mode:
        prior=json.loads((a.data/'previous-ravel-smoke.json').read_text())['manifest']['calibration']
        old={h for k,hs in prior.items() if k.startswith('entity_test:') for h in hs}
        source=(a.data/'tinyllama_city_entity_test.json').read_bytes()
        assert hashlib.sha256(source).hexdigest()=='0bc33c595c6e7fc0506d9792f5a587af81366503b76d6e99434abd9285ac240c'
        rows=json.loads(source)
        old_rows=[(k,r) for k,g in rows.items() if k.endswith('-val') for r in g if hash_key(r) in old]
        assert len(old_rows)==3
        old_groups={k for k,r in old_rows}
        fit=cause+[r for rs in nuisance.values() for r in rs]
        known=[r for _,r in old_rows]+fit
        seen_prompts={r[k] for r in known for k in ('input','source_input')}
        seen_entities={r[k] for r in known for k in ('entity','source_entity')}
        for attr in ('Country',*other):
            for k,group in rows.items():
                if k in old_groups or not k.endswith('-val') or prompt_to_attr.get(k.removesuffix('-val'))!=attr:
                    continue
                picked=[]
                for r in group:
                    ps={r['input'],r['source_input']}; es={r['entity'],r['source_entity']}
                    if not valid(r) or ps & seen_prompts or es & seen_entities:continue
                    if any(ps & p or es & e for _,p,e in picked):continue
                    picked.append((r,ps,es))
                    if len(picked)==a.cap:
                        cal[f'entity_test:{attr}']=[r for r,_,_ in picked]
                        for _,ps,es in picked:seen_prompts.update(ps);seen_entities.update(es)
                        break
                if f'entity_test:{attr}' in cal:break
        assert len(cal)==3, 'Could not freeze fresh entity/template groups'
    for f in (() if a.training_curve or a.reference_mode else ('context_test','entity_test')):
        # Public mixed JSON; -test entries are never joined into a dataset or scored.
        rows=load(f)
        for attr in ['Country',*other]:
            candidates=[r for name, group in rows.items() if name.endswith('-val')
                        and prompt_to_attr.get(name.removesuffix('-val'))==attr for r in group]
            cal[f'{f}:{attr}']=take(candidates,a.cap)
    train_keys = {key(r) for r in cause+[r for xs in nuisance.values() for r in xs]}
    assert not train_keys & {key(r) for items in cal.values() for r in items}
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=dict(cause=[hash_key(r) for r in cause],
        nuisance={k:[hash_key(r) for r in v] for k,v in nuisance.items()},
        calibration={k:[hash_key(r) for r in v] for k,v in cal.items()},
        seed=585,rank=8,layer=14,steps=a.steps,cap=a.cap,source=pin)
    if a.reference_mode:
        manifest['offset']=off
        manifest['fresh_groups']={k:sorted({r['split'] for r in rs}) for k,rs in cal.items()}
        manifest['fresh_entities']={k:sorted({r[z] for r in rs for z in ('entity','source_entity')}) for k,rs in cal.items()}
        manifest['excluded_prior_entity_templates']=sorted(old_groups)
        with (a.out/'manifest.json').open('x') as f: json.dump(manifest,f,indent=2)

    if a.strong_reference:
        manifest['offset']=off
        manifest['diagnostic_pairs']=[hash_key(r) for r in take(raw_train['Country-train'],100)[96:100]]
        assert not set(manifest['diagnostic_pairs']).intersection(manifest['cause'])
        with (a.out/'manifest.json').open('x') as f: json.dump(manifest,f,indent=2)
    print(json.dumps(manifest,indent=2))
    if a.prepare_only:
        return
    from utils import intervention_utils as scorer
    from utils.intervention_utils import get_intervention_config,train_intervention_step,eval_with_interventions
    from functools import partial
    scorer.get_dataloader=partial(scorer.get_dataloader,shuffle=False)
    from methods.distributed_alignment_search import LowRankRotatedSpaceIntervention
    import pyvene as pv
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side='left')
    tokenizer.pad_token=tokenizer.eos_token
    checkpoint=None
    if a.row_cache_profile or a.row_cache_capacity or a.strong_reference:
        with (a.model/'model.safetensors').open('rb') as f:
            checkpoint=hashlib.file_digest(f,'sha256').hexdigest()
        if checkpoint!='37c9d8d6854b0df312f1a5e688ef9d3ff729081f42d37b892fd95a45df12230c':
            raise ValueError('Row reuse validated only on pinned public BF16 TinyLlama')
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16, device_map={'':'cpu'}, low_cpu_mem_usage=True, use_safetensors=True).eval()
    assert not any(p.is_cuda for p in model.parameters())
    cause_prompts={r['split'] for r in cause}
    def batch(rows):
        ds=Dataset.from_list([decorate(r) for r in rows])
        return next(iter(get_multitask_dataloader(ds,tokenizer=tokenizer,batch_size=len(rows),
                        prompt_max_length=48,output_max_length=6,cause_tasks=cause_prompts,first_n=3)))
    def make_intervenable():
        cfg=get_intervention_config(type(model),'block_output',14,LowRankRotatedSpaceIntervention,
                                    intervention_dimension=8)
        x=pv.IntervenableModel(cfg,model); x.set_device(model.device); x.disable_model_gradients()
        layers=[v[0] if isinstance(v,(tuple,list)) else v for v in x.interventions.values()]
        return x,layers
    if a.prior_checkpoint:
        with a.prior_checkpoint.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        assert digest=='302a6d396808cc5c803fe10181bee415bce14d275421e948c7bf06ac784f0680'
        seed()
        prior_x,prior_layers=make_intervenable()
        prior=torch.load(a.prior_checkpoint,weights_only=True,map_location='cpu')
        for v,w in zip(prior_layers,prior['intervention'],strict=True):v.load_state_dict(w)
        assert [v['step'].item() for v in prior['optimizer']['state'].values()]==[12.]
        # Exactly four official train pairs (not the earlier validation prompts).
        # Original training tokenizer preserves Country source-label targets.
        diag=take(raw_train['Country-train'],100)[96:100]
        diag_prompts={r['split'] for r in diag}
        ds=Dataset.from_list([decorate(r) for r in diag])
        b=next(iter(get_multitask_dataloader(ds,tokenizer=tokenizer,batch_size=4,
              prompt_max_length=48,output_max_length=6,cause_tasks=diag_prompts,first_n=3)))
        def measure():
            with torch.no_grad():
                f=train_intervention_step(prior_x,b,positions,pad_token_id=tokenizer.pad_token_id)
            logits=f.logits[:,-4:-1].float()
            y=b['labels'][:,:3]; mask=(y>=0)&(y!=tokenizer.pad_token_id)
            assert mask[:,0].all()
            lp=logits.log_softmax(-1).gather(-1,y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            row_ce=-(lp*mask).sum(-1)/mask.sum(-1)
            first=logits[:,0,:]; target=first.gather(-1,y[:,:1]).squeeze(-1)
            others=first.clone();others.scatter_(-1,y[:,:1],-float('inf'))
            return [dict(ce=float(row_ce[i]),first_target_logp=float(lp[i,0]),
                 first_margin=float(target[i]-others[i].max()),first_rank=1+int((first[i]>target[i]).sum()),
                 first_top1=bool(first[i].argmax()==y[i,0])) for i in range(len(first))]
        edited=measure()
        restore=[v.forward for v in prior_layers]
        try:
            for v in prior_layers:v.forward=lambda base,source,subspaces=None:base
            native=measure()
        finally:
            for v,fwd in zip(prior_layers,restore,strict=True):v.forward=fwd
        rows=[dict(row=hashlib.sha256(json.dumps((x,y),ensure_ascii=False).encode()).hexdigest(),noop=n,edited=e)
            for x,y,n,e in zip(b['input'],b['source_input'],native,edited,strict=True)]
        with (a.out/'prior-fit-margins.json').open('x') as f:json.dump(dict(checkpoint=digest,rows=rows),f,indent=2)
        print('prior train-only margins',json.dumps(rows),flush=True)
        del prior_x,prior_layers,prior,b
        gc.collect()
    from frozen_ravel_donor import FrozenCache,RunnerRowCache
    profile=a.cache_profile or a.row_cache_profile
    def select(batch,indices):
        return {k:(v[indices] if torch.is_tensor(v) else [v[i] for i in indices])
                for k,v in batch.items()}
    def join(a,b):
        return {k:(torch.cat([a[k],b[k]]) if torch.is_tensor(a[k]) else a[k]+b[k]) for k in a}
    def state(arm, use_cache=False, row_capacity=0):
        seed()
        cfg=get_intervention_config(type(model),'block_output',14,LowRankRotatedSpaceIntervention,
                                    intervention_dimension=8)
        x=pv.IntervenableModel(cfg,model)
        x.set_device(model.device)
        x.disable_model_gradients()
        layers=[v[0] if isinstance(v,(tuple,list)) else v for v in x.interventions.values()]
        params=[p for v in layers for p in v.rotate_layer.parameters()]
        optim=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
        cache=RunnerRowCache(x,14,torch,row_capacity,checkpoint) if row_capacity else (FrozenCache(x,14,torch) if use_cache else None)
        def sha(t):
            return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        logs=[]; probe=[]; first=0; prev_wall=0.
        if a.resume:
            ck=torch.load(a.resume,weights_only=True,map_location='cpu')
            assert ck['manifest']==manifest
            first=ck['step']; assert first in (4,8,12,16,24) and first<a.steps
            for v,w in zip(layers,ck['intervention'],strict=True):v.load_state_dict(w)
            optim.load_state_dict(ck['optimizer'])
            assert [int(v['step']) for v in optim.state.values()]==[first]
            torch.set_rng_state(ck['torch_rng'])
            logs=ck['trace']; probe=ck['probe']; prev_wall=ck['wall_seconds']
            print('resumed from exact update',first,flush=True)
        def train_probe(n_updates):
            with torch.no_grad():
                inputs=batch(cause[:2])
                out=train_intervention_step(x,inputs,positions,pad_token_id=tokenizer.pad_token_id)
                y=inputs['labels'][:,:3]
                loss=compute_cross_entropy_loss(out.logits.float(),y,pad_token_id=tokenizer.pad_token_id,next_n_tokens=3)
                probe.append(dict(updates=n_updates,cause_train_ce=float(loss)))
        start=time.monotonic()
        if (a.training_curve or a.reference_mode) and first==0:
            train_probe(0)
        original_batch=None
        for step in range(first,a.steps):
            i=[0,0,1,2][step] if a.cache_profile else step
            step_start=time.monotonic()
            # DAS repeats its two cause examples to match examples/steps, not iso exposure.
            active=cause[2*i:2*i+2]
            rows=active+active if arm=='das' else active+[nuisance[k][i] for k in other]
            if a.row_cache_profile and step>0:
                positive=[i for i,label in enumerate(original_batch['split']) if label in cause_prompts]
                negative=[i for i,label in enumerate(original_batch['split']) if label not in cause_prompts]
                assert len(positive)==len(negative)==2
                if step==1: inputs=original_batch
                elif step==2: inputs=select(original_batch,[negative[1],positive[0],negative[0],positive[0]])
                else:
                    new=batch(cause[2:4]+[nuisance[k][1] for k in other])
                    np_=[i for i,label in enumerate(new['split']) if label in cause_prompts]
                    nn_=[i for i,label in enumerate(new['split']) if label not in cause_prompts]
                    inputs=join(select(original_batch,[positive[1],negative[0]]),select(new,[np_[0],nn_[0]]))
            else:
                inputs=original_batch if a.cache_profile and step==1 else batch(rows)
            if profile and step==0: original_batch=inputs
            f=cache.step(inputs,positions,tokenizer.pad_token_id) if cache else train_intervention_step(x,inputs,positions,pad_token_id=tokenizer.pad_token_id)
            y=inputs['labels'][:,:3]
            ce=lambda pred, target: compute_cross_entropy_loss(pred,target,pad_token_id=tokenizer.pad_token_id,next_n_tokens=3)
            if arm=='projected':
                # Preserve MDAS's exact pooled token CE gradient when gradients are aligned.
                idx=torch.tensor([z in cause_prompts for z in inputs['split']],dtype=torch.bool)
                assert idx.sum()==2
                n=(y!=tokenizer.pad_token_id)&(y>=0)
                w=n[idx].sum()/n.sum()
                loss,corr=projected_objective(w*ce(f.logits[idx],y[idx]),
                    (1-w)*ce(f.logits[~idx],y[~idx]),params,torch)
            else:
                loss,corr=ce(f.logits,y),0.
            assert torch.isfinite(loss)
            loss.backward()
            if profile:
                trace=dict(logits=sha(f.logits),gradients=[sha(p.grad) for p in params])
            optim.step()
            optim.zero_grad(set_to_none=True)
            rec=dict(loss=float(loss.detach()),correction=corr)
            if cache: rec['donor_cache']=cache.event
            if profile: rec['trace']={**trace,'parameters':[sha(p) for p in params]}
            if a.row_cache_profile:
                rec['ordered_pair_sha256']=[hashlib.sha256(json.dumps((b,d),ensure_ascii=False).encode()).hexdigest() for b,d in zip(inputs['input'],inputs['source_input'],strict=True)]
            if a.training_curve or a.reference_mode:
                rec['seconds']=time.monotonic()-step_start
                norms=[float(p.detach().float().norm()) for p in params]
                assert all(np.isfinite(norms))
                rec['parameter_norms']=norms
            logs.append(rec)
            del f,inputs
            if (a.training_curve or a.reference_mode) and step+1 in ((1,4,8,12,16,24,32) if a.strong_reference else (1,4,8,a.steps)):
                train_probe(step+1)
                if a.reference_mode or a.strong_reference:
                    with (a.out/f'fit-{step+1:02}.json').open('x') as f:
                        json.dump(dict(trace=logs,fixed_train_probe=probe,wall_seconds=time.monotonic()-start),f,indent=2)
                    if step+1 in (4,8,12,16,24,32):
                        info=dict(intervention=[v.state_dict() for v in layers],optimizer=optim.state_dict())
                        if a.strong_reference:info.update(step=step+1,manifest=manifest,torch_rng=torch.get_rng_state(),
                                                         trace=logs,probe=probe,wall_seconds=prev_wall+time.monotonic()-start)
                        out=a.out/f'mdas-step-{step+1:02}.pt'
                        stage=out.with_suffix('.partial')
                        torch.save(info,stage); stage.replace(out)
                    print('verified training checkpoint',step+1,probe[-1],flush=True)
        print(arm,logs,flush=True)
        if a.training_curve:
            return logs,dict(fixed_train_probe=probe,wall_seconds=prev_wall+time.monotonic()-start)
        gathered={}
        ordered=[(k,r) for k,rows in cal.items() for r in rows]
        baseline={}; raw_original=[]; raw_edited=[]
        def record(preds,labels,eval_label_type,**kwargs):
            result=compute_metrics(preds,labels,**kwargs)
            pred=torch.cat(preds)
            label=torch.cat(labels)
            assert len(pred)==len(label)==len(ordered)
            if a.reference_mode:
                original=torch.cat(kwargs['extra_labels']['base_outputs'])
                baseline[eval_label_type]=[compute_metrics([p[None]],[y[None]],**kwargs)
                    for p,y in zip(original,label,strict=True)]
                if not raw_original:
                    raw_original.extend(original.tolist()); raw_edited.extend(pred.tolist())
            gathered[eval_label_type]=[
                compute_metrics([p[None]],[y[None]],**kwargs)
                for p,y in zip(pred,label,strict=True)]
            return result
        metrics=eval_with_interventions(x,
            {'all-val':Dataset.from_list([decorate(r) for _,r in ordered])},
            positions,tokenizer,record,max_new_tokens=3,eval_batch_size=min(6,len(ordered)))
        assert set(gathered)=={'labels','base_labels'}
        case_metrics=[dict(stratum=k,row=hash_key(r),
                         metrics={kind:scores[i] for kind,scores in gathered.items()},
                         **(dict(noop={kind:scores[i] for kind,scores in baseline.items()},
                                 noop_ids=raw_original[i],edited_ids=raw_edited[i]) if a.reference_mode else {}))
                      for i,(k,r) in enumerate(ordered)]
        return logs,dict(cases=case_metrics,last_generation_batch=metrics,fixed_train_probe=probe,wall_seconds=time.monotonic()-start)
    results={}
    if a.row_cache_profile:
        for name,capacity in [('ordinary',0),('row-cached',16)]:
            results[name]=state('projected',row_capacity=capacity)
            with (a.out/f'{name}.json').open('x') as f:
                json.dump(dict(manifest=manifest,schedule=['first','warm-repeat','mixed-duplicate','partial-miss'],result=results[name]),f,indent=2)
            gc.collect()
        off,on=results['ordinary'],results['row-cached']
        assert off[1]['fixed_train_probe']==on[1]['fixed_train_probe']
        assert [(r['donor_cache']['hits'],r['donor_cache']['captures']) for r in on[0]]==[(0,1),(4,0),(4,0),(2,1)]
        for r,s in zip(off[0],on[0],strict=True):
            assert (r['ordered_pair_sha256'],r['loss'],r['correction'],r['trace'])==(s['ordered_pair_sha256'],s['loss'],s['correction'],s['trace'])
        print('Exact real native/row-cache mixed optimizer trace parity')
        return
    if a.cache_profile:
        for name, mode in [('ordinary',False),('cached',True)]:
            results[name]=state('projected',mode)
            with (a.out/f'{name}.json').open('x') as f:
                json.dump(dict(manifest=manifest,schedule=[0,0,1,2],result=results[name]),f,indent=2)
            gc.collect()
        off,on=results['ordinary'],results['cached']
        assert off[1]['fixed_train_probe']==on[1]['fixed_train_probe']
        assert [s['donor_cache']['hit'] for s in on[0]]==[False,True,False,False]
        for r,s in zip(off[0],on[0],strict=True):
            assert (r['loss'],r['correction'],r['trace'])==(s['loss'],s['correction'],s['trace'])
        print('Exact real native/cache optimizer trace parity')
        return
    for arm in ([a.arm] if a.arm else ['das','mdas','projected']):
        results[arm]=state(arm,a.cache_donors,a.row_cache_capacity)
        with (a.out/f'{arm}.json').open('x') as f:
            json.dump(dict(manifest=manifest,result=results[arm]),f,indent=2,
                      default=lambda x: x.item())
        gc.collect()
    print("Requested calibration arms complete; no test metrics or promotion")

if __name__=='__main__':
    main()
