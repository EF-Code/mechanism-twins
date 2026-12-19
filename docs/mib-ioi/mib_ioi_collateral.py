import argparse, hashlib, json, random, runpy, sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--code',type=Path,required=True)
p.add_argument('--model-dir',type=Path,required=True)
p.add_argument('--data',type=Path,required=True)
p.add_argument('--take',type=int,default=24,choices=(24,))
p.add_argument('--out',type=Path,required=True)
p.add_argument('--seed',type=int,default=585,choices=(585,))
p.add_argument('entry',choices=('ioi_learn_linear_params','ioi_baselines'))
p.add_argument('args',nargs=argparse.REMAINDER)
a=p.parse_args()
sys.path[:0]=[str(a.code),str(a.code/'CausalAbstraction'),str(a.code/'baselines/ioi_baselines')]
import torch
from datasets import Dataset
import tasks.hf_dataloader as loader,ioi_utils
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
if a.take is not None and a.take < 1:
    p.error('--take must be positive')
if a.seed is not None:
    import numpy as np
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
expected = {
    'train': '2ee41861d725eee2b71da3846872d5e5ea29d9d8c9aa3a8954f8430584b2f243',
    'test': '030354654ea1b0b0147eb07f427be0f1ac71beed63a784a76d1581f52e722ebc',
}
for name, digest in {
    'model.safetensors':'248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707',
    'config.json':'0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4',
    'tokenizer.json':'8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6',
    'tokenizer_config.json':'5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f',
}.items():
    with (a.model_dir/name).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != digest:
            raise ValueError(f'Incorrect model artifact: {name}')
def pinned_data(dataset,name,*,split,token):
    if dataset!='mib-bench/ioi' or split not in ('train','test'):
        raise ValueError('Only pinned public IOI train/test are permitted')
    split, lo, hi = {'train': ('train',0,24),'test':('train',24,36)}[split]
    if phase == 'held': split,lo,hi = 'test',10,30
    raw=(a.data/(split+'.json')).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected[split]:
        raise ValueError(f'Incorrect dataset revision: {split}')
    rows=json.loads(raw)
    return Dataset.from_list(rows[lo:hi])
phase='cal'
loader.load_dataset=pinned_data
orig=ioi_utils.get_model_config
def pinned_model(model_name):
    if model_name != 'gpt2': raise ValueError('only pinned GPT-2 authorized')
    return {**orig(model_name),'model_path':str(a.model_dir)}
ioi_utils.get_model_config=pinned_model
import numpy as np

HEADS = [(7,3),(7,9),(8,6),(8,10)]
CONDITIONS = ('s1_io_flip','s2_io_flip','s1_ioi_flip_s2_ioi_flip')
TARGET = ['output_position']
LAMBDAS = (0., .25, 1.)

def reset_seed():
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

def nuisance(delta, settings, tokenizer):
    """Mean square per row over non-name logits, invariant to common shifts."""
    mask=torch.ones_like(delta,dtype=torch.bool)
    for i, setting in enumerate(settings):
        exclude = {tokenizer.encode(prefix+setting[k].lstrip(),add_special_tokens=False)[0]
                   for k in ('name_A','name_B','name_C') for prefix in ('', ' ')}
        mask[i,list(exclude)] = False
    kept=delta.masked_fill(~mask,0.)
    count=mask.sum(dim=-1)
    mean=kept.sum(dim=-1)/count
    return ((kept-mean.unsqueeze(-1)).masked_fill(~mask,0.).square().sum(dim=-1)
            /count)

def penalized_loss(weight):
    from experiments.pyvene_core import _prepare_intervenable_inputs
    def loss(pipeline,intervenable_model,batch,model_units_list):
        base,donor,locations,subspaces = _prepare_intervenable_inputs(
            pipeline,batch,model_units_list)
        original, edited = intervenable_model(
            base, donor, unit_locations=locations, subspaces=subspaces,
            output_original_output=True)
        logits=edited.logits[:,-1,:]
        settings=batch['setting']
        target=ioi_utils.custom_loss(logits,settings,pipeline)
        drift=nuisance(logits-original.logits[:,-1,:].detach(),settings,
                       pipeline.tokenizer).mean()
        return target+weight*drift, {'mse':target.item(),'rmse':target.item()**.5}, {
            'batch_size':len(settings),'avg_logit_diff':np.mean([s['logit_diff'] for s in settings])}
    return ioi_utils.ioi_loss_and_metric_fn if not weight else loss

def row_key(row):
    return hashlib.sha256(row['input']['raw_input'].strip().encode()).hexdigest()

def evaluate(exp, data):
    import experiments.intervention_experiment as driver
    inner=driver._run_interchange_interventions
    def capture(*args,**kwargs):
        result=inner(*args,**kwargs)
        edited.extend(torch.cat(result,dim=0).squeeze(1))
        return result
    out={}
    for condition,dataset in data.items():
        edited=[]
        driver._run_interchange_interventions=capture
        try:
            official=exp.perform_interventions({condition:dataset},target_variables_list=[TARGET])
        finally:
            driver._run_interchange_interventions=inner
        unit,=official['dataset'][condition]['model_unit'].values()
        scores=unit['output_position']['scores']
        labeled=list(exp.causal_model.label_counterfactual_data(dataset,TARGET))
        ref=[]
        for i in range(0,len(labeled),exp.config['evaluation_batch_size']):
            batch=labeled[i:i+exp.config['evaluation_batch_size']]
            ref.extend(exp.pipeline.generate([r['input']['raw_input'] for r in batch])['scores'][0])
        assert len(labeled)==len(ref)==len(edited)==len(scores)
        drifts=nuisance(torch.stack(edited)-torch.stack(ref),
                        [r['setting'] for r in labeled],exp.pipeline.tokenizer)
        assert torch.isfinite(drifts).all() and np.isfinite(scores).all()
        out[condition]=[dict(row=row_key(r),mse=mse,nuisance=float(drift))
                       for r,mse,drift in zip(labeled,scores,drifts)]
    return out

def means(data):
    return {k:float(np.mean([r[k] for rr in data.values() for r in rr]))
            for k in ('mse','nuisance')}

def write(name,obj):
    dest=a.out/name
    with dest.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')

def compare(pipeline, task, token_positions, train_data, test_data, config, target_variables,
            checker, verbose, results_dir, model_dir, heads_list, skip):
    from CausalAbstraction.experiments.attention_head_experiment import PatchAttentionHeads
    from CausalAbstraction.experiments.filter_experiment import FilterExperiment
    from tasks.IOI_task.ioi_task import get_counterfactual_datasets
    global phase
    assert target_variables==TARGET and heads_list==HEADS
    assert list(train_data)==[k+'_train' for k in CONDITIONS]
    assert list(test_data)==[k+'_test' for k in CONDITIONS]
    assert config['n_features']==32 and config['training_epoch']==2
    fit_keys={row_key(r) for ds in train_data.values() for r in ds}
    cal_keys={row_key(r) for ds in test_data.values() for r in ds}
    assert not fit_keys & cal_keys, 'Fit/cal base prompts overlap'
    arms={}; cal={}
    for weight in LAMBDAS:
        reset_seed()
        exp=PatchAttentionHeads(pipeline,task,heads_list,token_positions,checker,
            config={**config,'method_name':'DAS','loss_and_metric_fn':penalized_loss(weight)})
        exp.train_interventions(train_data,TARGET,method='DAS',verbose=True,
                                model_dir=str(a.out/f'weights-{weight}'))
        arms[weight]=exp
        cal[weight]=evaluate(exp,test_data)
    scores={w:means(c) for w,c in cal.items()}
    feasible=[w for w in LAMBDAS[1:] if scores[w]['mse']<=1.05*scores[0.]['mse']
              and scores[w]['nuisance']<scores[0.]['nuisance']]
    chosen=min(feasible,key=lambda w:(scores[w]['nuisance'],w)) if feasible else None
    write('cal-lock.json',dict(chosen=chosen,fit_counts={k:len(x) for k,x in train_data.items()},
                             scores=scores,rows=cal,seed=a.seed))
    if chosen is None:
        return
    phase='held'
    from tasks.hf_dataloader import load_hf_dataset
    from tasks.IOI_task.ioi_task import parse_ioi_example
    held=load_hf_dataset('mib-bench/ioi','test',parse_ioi_example,ignore_names=['random','abc'])
    held={k+'_test':held[k+'_test'] for k in CONDITIONS}
    assert not (fit_keys|cal_keys) & {row_key(r) for ds in held.values() for r in ds}, 'Held base overlap'
    held=FilterExperiment(pipeline, task, ioi_utils.filter_checker).filter(
        held,verbose=True,batch_size=config['evaluation_batch_size'])
    results={weight:evaluate(arms[weight],held) for weight in (0.,chosen)}
    write('held.json',dict(chosen=chosen,rows=results))
    for condition,base in results[0.].items():
        candidate=results[chosen][condition]
        assert [x['row'] for x in base]==[x['row'] for x in candidate]
    print('held', {w:means(rows) for w,rows in results.items()})

a.out=a.out.resolve()
a.out.mkdir(exist_ok=True,parents=True)
if a.entry=='ioi_baselines':
    import CausalAbstraction.experiments.aggregate_experiments as aggregate
    aggregate.attention_head_baselines=compare
entry=a.code/'baselines/ioi_baselines'/(a.entry+'.py')
sys.argv=[str(entry),*a.args]
runpy.run_path(str(entry),run_name='__main__')
