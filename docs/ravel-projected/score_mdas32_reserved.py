"""One fixed no-training read of the previously reserved public entity-val cases."""
import argparse
import hashlib
import json
import subprocess
import sys
from functools import partial
from pathlib import Path
import time

def main():
    p=argparse.ArgumentParser()
    for name in ('ravel','model','entity','positions','reservation','checkpoint','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    pin='e421fc9e132b3613b1d0020f856d539217fb30ca'
    assert subprocess.check_output(['git','-C',str(a.ravel),'rev-parse','HEAD'],text=True).strip()==pin
    sys.path[:0]=[str(a.ravel/'src')]
    import torch
    import pyvene as pv
    from datasets import Dataset,disable_progress_bar
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from methods.distributed_alignment_search import LowRankRotatedSpaceIntervention
    from utils import intervention_utils as scorer
    from utils.metric_utils import compute_metrics
    torch.set_num_threads(1);torch.set_num_interop_threads(1);disable_progress_bar()
    def checked(path,sha):
        with path.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        assert digest==sha,(path.name,digest)
        return digest
    model_digest=checked(a.model/'model.safetensors','37c9d8d6854b0df312f1a5e688ef9d3ff729081f42d37b892fd95a45df12230c')
    ck_digest=checked(a.checkpoint,'be4ba8164eb8d6b0db67b144a3ff9a9b10d8c45d7f3592ebda403e31e5f7310e')
    checked(a.entity,'0bc33c595c6e7fc0506d9792f5a587af81366503b76d6e99434abd9285ac240c')
    checked(a.positions,'d7abd91087075debc010408106e6cca4e7148ad2bde4f76842de523e5b547567')
    reserve_raw=a.reservation.read_bytes()
    reserve=json.loads(reserve_raw)
    assert not reserve['scored']
    def key(r):
        return hashlib.sha256(json.dumps((r['input'],r['source_input']),ensure_ascii=False).encode()).hexdigest()
    data=json.loads(a.entity.read_bytes())
    raw_positions=json.loads(a.positions.read_bytes())
    positions={k:dict(inv_position=[48+v],max_input_length=48) for k,v in raw_positions.items()}
    ordered=[]
    for attr in ('Country','Language','Continent'):
        for item in reserve['selected'][attr]:
            assert item['group'].endswith('-val')
            row,=[r for r in data[item['group']] if key(r)==item['pair_sha256']]
            assert [row['entity'],row['source_entity']]==item['entities']
            assert row['label']!=row['inv_label'] and {row['split'],row['source_split']}<=positions.keys()
            ordered.append((attr,item,{**row,'label':'0'+row['label'],'inv_label':'0'+row['inv_label']}))
    assert len(ordered)==12 and len({r[1]['pair_sha256'] for r in ordered})==12
    ck=torch.load(a.checkpoint,weights_only=True,map_location='cpu')
    assert ck['step']==32 and ck['manifest']['calibration']=={} and ck['manifest']['offset']==160
    assert [int(v['step']) for v in ck['optimizer']['state'].values()]==[32]
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side='left')
    tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,
                device_map={'':'cpu'},low_cpu_mem_usage=True,use_safetensors=True).eval()
    torch.manual_seed(585)
    cfg=scorer.get_intervention_config(type(model),'block_output',14,LowRankRotatedSpaceIntervention,
                                        intervention_dimension=8)
    x=pv.IntervenableModel(cfg,model)
    x.set_device(model.device);x.disable_model_gradients()
    layers=[v[0] if isinstance(v,(tuple,list)) else v for v in x.interventions.values()]
    for v,w in zip(layers,ck['intervention'],strict=True):v.load_state_dict(w)
    scorer.get_dataloader=partial(scorer.get_dataloader,shuffle=False)
    per={}
    def record(preds,labels,eval_label_type,**kw):
        aggregate=compute_metrics(preds,labels,**kw)
        edited=torch.cat(preds)[:,-3:]
        original=torch.cat(kw['extra_labels']['base_outputs'])[:,-3:]
        y=torch.cat(labels)[:,-3:]
        assert len(y)==len(ordered)
        per[eval_label_type]=[
           dict(expected=target.tolist(),native_ids=u.tolist(),edited_ids=v.tolist(),
                native=compute_metrics([u[None]],[target[None]],**kw),
                edited=compute_metrics([v[None]],[target[None]],**kw))
           for u,v,target in zip(original,edited,y,strict=True)]
        return aggregate
    start=time.monotonic()
    scorer.eval_with_interventions(x,{'reserved-val':Dataset.from_list([z[2] for z in ordered])},
            positions,tok,record,max_new_tokens=3,eval_batch_size=6)
    rows=[]
    for i,(attr,spec,_) in enumerate(ordered):
        row=per['labels' if attr=='Country' else 'base_labels'][i]
        rows.append(dict(attribute=attr,**spec,**row))
    totals={}
    for k in ('Country','Language','Continent','Isolation','All'):
        rs=[r for r in rows if k=='All' or r['attribute']==k or (k=='Isolation' and r['attribute']!='Country')]
        totals[k]=dict(cases=len(rs),native=sum(r['native']['accuracy']==1 for r in rs),
                      edited=sum(r['edited']['accuracy']==1 for r in rs),
                      incorrect_to_correct=sum(r['native']['accuracy']==0 and r['edited']['accuracy']==1 for r in rs),
                      correct_to_incorrect=sum(r['native']['accuracy']==1 and r['edited']['accuracy']==0 for r in rs),
                      greedy_suffix_changed=sum(r['native_ids']!=r['edited_ids'] for r in rs))
    out=dict(scope='One fixed checkpoint, 12 reserved official entity-validation pairs, no selection',
             checkpoint_sha256=ck_digest,model_sha256=model_digest,
             reservation_sha256=hashlib.sha256(reserve_raw).hexdigest(),seconds=time.monotonic()-start,
             totals=totals,rows=rows)
    with a.out.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(totals,sort_keys=True))
if __name__=='__main__':main()
