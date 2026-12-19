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
    split, lo, hi = {'train': ('train',36,60),'test':('train',60,80)}[split]
    if phase == 'held': split,lo,hi = 'test',30,62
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
ARMS = ('das', 'projected')

def reset_seed():
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

def noop(row, setting):
    base = row['input'] if 'input' in row else row
    return setting['output_position'] == int(base['name_C'] == base['name_A'])

def projected_loss(pipeline, model, batch, units):
    from experiments.pyvene_core import _prepare_intervenable_inputs
    base, donor, locations, subspaces = _prepare_intervenable_inputs(pipeline, batch, units)
    original, edited = model(base, donor, unit_locations=locations, subspaces=subspaces,
                             output_original_output=True)
    original, edited = original.logits[:,-1,:].detach(), edited.logits[:,-1,:]
    settings = batch['setting']
    official = torch.stack([ioi_utils.checker(logits, setting, pipeline)
                            for logits,setting in zip(edited,settings)])
    is_noop = [noop(row, setting) for row,setting in zip(batch['input'],settings)]
    active = [i for i,v in enumerate(is_noop) if not v]
    negative = [i for i,v in enumerate(is_noop) if v]
    target = official[active].mean() if active else 0. * official.mean()
    if negative:
        drift = torch.stack([(ioi_utils.log_diff(edited[i], settings[i], pipeline)
                              - ioi_utils.log_diff(original[i], settings[i], pipeline)).square()
                             for i in negative]).mean()
    else:
        drift = 0. * official.mean()
    params = [p for p in model.parameters() if p.requires_grad]
    gc = torch.autograd.grad(target, params, retain_graph=True, allow_unused=True)
    gi = torch.autograd.grad(drift, params, retain_graph=True, allow_unused=True)
    with torch.no_grad():
        pairs = [(x,y) for x,y in zip(gc,gi) if x is not None and y is not None]
        if not pairs:
            raise RuntimeError('No shared learnable parameters for projection')
        dot = sum((x*y).sum() for x,y in pairs)
        norm = sum(x.square().sum() for x,y in pairs)
        correction = (dot / norm.clamp_min(1e-12)).clamp(max=0.)
    loss = (1.-correction)*target + drift
    # d(loss) equals target gradient plus isolation gradient projected only on conflict.
    return loss, {'mse':official.mean().item(), 'rmse':official.mean().item()**.5}, {
        'batch_size':len(settings),'avg_logit_diff':np.mean([v['logit_diff'] for v in settings]),
        'n_negative':len(negative),'projection_correction':float(correction)}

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
        out[condition] = []
        for r,mse,e,o in zip(labeled,scores,edited,ref,strict=True):
            setting = r['setting']
            isolation = float((ioi_utils.log_diff(e,setting,exp.pipeline)
                              -ioi_utils.log_diff(o,setting,exp.pipeline)).square())
            assert np.isfinite([mse,isolation]).all()
            out[condition].append(dict(row=row_key(r),mse=mse,isolation=isolation,
                                       noop=noop(r,setting)))
    return out

def contrast(rows):
    assert list(rows['das']) == list(rows['projected'])
    clusters = {}
    counts = dict(active=0,noop=0)
    for condition, baseline in rows['das'].items():
        for b,p in zip(baseline,rows['projected'][condition],strict=True):
            assert (b['row'],b['noop']) == (p['row'],p['noop'])
            c = clusters.setdefault(b['row'],np.zeros(6))
            offset = 3 if b['noop'] else 0
            k = 'isolation' if b['noop'] else 'mse'
            counts['noop' if b['noop'] else 'active'] += 1
            c[offset:offset+3] += [b[k],p[k],1]
    all_rows = np.stack(list(clusters.values()))
    sums=all_rows.sum(axis=0)
    rng=np.random.default_rng(585)
    draws=all_rows[rng.integers(len(all_rows),size=(5000,len(all_rows)))].sum(axis=1)
    valid = (draws[:,2]>0)&(draws[:,5]>0)&(draws[:,0]>0)
    draws=draws[valid]
    assert len(draws)>4900 and sums[2]>0 and sums[5]>0 and sums[0]>0
    md=(draws[:,1]-draws[:,0])/draws[:,0]
    iso=(draws[:,4]-draws[:,3])/draws[:,5]
    return dict(counts=counts,n_prompts=len(clusters),cause_mse=list(sums[:2]/sums[2]),
                isolation_mse=list(sums[3:5]/sums[5]),cause_relative_upper95=float(np.percentile(md,95)),
                isolation_absolute_upper95=float(np.percentile(iso,95)),
                cause_relative_ci95=np.percentile(md,[2.5,97.5]).tolist(),
                isolation_absolute_ci95=np.percentile(iso,[2.5,97.5]).tolist())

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
    for arm in ARMS:
        reset_seed()
        objective = ioi_utils.ioi_loss_and_metric_fn if arm == 'das' else projected_loss
        exp = PatchAttentionHeads(pipeline,task,heads_list,token_positions,checker,
            config={**config,'method_name':'DAS','loss_and_metric_fn':objective})
        exp.train_interventions(train_data,TARGET,method='DAS',verbose=True,
                                model_dir=str(a.out/f'weights-{arm}'))
        arms[arm]=exp
        cal[arm]=evaluate(exp,test_data)
    scores=contrast(cal)
    advance = scores['cause_relative_upper95'] <= .05 and scores['isolation_absolute_upper95'] < 0
    write('cal-lock.json',dict(advance=advance,fit_counts={k:len(x) for k,x in train_data.items()},
                             contrast=scores,rows=cal,seed=a.seed))
    print('calibration',scores,'advance',advance)
    if not advance:
        return
    phase='held'
    from tasks.hf_dataloader import load_hf_dataset
    from tasks.IOI_task.ioi_task import parse_ioi_example
    held=load_hf_dataset('mib-bench/ioi','test',parse_ioi_example,ignore_names=['random','abc'])
    held={k+'_test':held[k+'_test'] for k in CONDITIONS}
    assert not (fit_keys|cal_keys) & {row_key(r) for ds in held.values() for r in ds}, 'Held base overlap'
    held=FilterExperiment(pipeline, task, ioi_utils.filter_checker).filter(
        held,verbose=True,batch_size=config['evaluation_batch_size'])
    results={arm:evaluate(arms[arm],held) for arm in ARMS}
    held_score=contrast(results)
    write('held.json',dict(contrast=held_score,rows=results))
    print('held',held_score)

a.out=a.out.resolve()
a.out.mkdir(exist_ok=True,parents=True)
if a.entry=='ioi_baselines':
    import CausalAbstraction.experiments.aggregate_experiments as aggregate
    aggregate.attention_head_baselines=compare
entry=a.code/'baselines/ioi_baselines'/(a.entry+'.py')
sys.argv=[str(entry),*a.args]
runpy.run_path(str(entry),run_name='__main__')
