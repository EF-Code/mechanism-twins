"""Train-only frozen donor-contrast basis on official RAVEL prompts and locations."""
import argparse, hashlib, json, subprocess, time
from pathlib import Path
import numpy as np

def fit_bases(cause,iso,rank,seed=585):
    a=normalize(cause); b=normalize(iso)
    merged=np.concatenate((a/np.sqrt(len(a)), b/np.sqrt(len(b))))
    _,_,v=np.linalg.svd(merged,full_matrices=False)
    x=a@v.T;y=b@v.T
    diff=x.T@x/len(a)-y.T@y/len(b)
    eig,rot=np.linalg.eigh(diff)
    random=np.random.default_rng(seed).standard_normal((a.shape[1],rank))
    return {'contrast':(v.T@rot[:,-rank:]).astype('float32'),
            'pooled_pca':v[:rank].T.astype('float32'),
            'random':np.linalg.qr(random)[0].astype('float32')},eig[-rank:]

def normalize(x):
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if not (norm>0).all(): raise ValueError('Zero donor delta')
    return x/norm

def toy():
    e=np.eye(8)
    c=np.stack([e[0],-e[0],e[1],-e[1]])
    iso=np.stack([e[2],-e[2],e[3],-e[3]])
    b,_=fit_bases(c,iso,2)
    p=b['contrast']@b['contrast'].T
    np.testing.assert_allclose(p,np.diag([1,1,0,0,0,0,0,0]),atol=1e-6)
    np.testing.assert_allclose(iso@p,0,atol=1e-6)
    for q in b.values(): np.testing.assert_allclose(q.T@q,np.eye(2),atol=1e-6)
    print('Known-subspace toy passes: full cause recovery, zero isolation leakage')

def main():
    p=argparse.ArgumentParser();p.add_argument('--toy',action='store_true')
    for k in ('ravel','model','train','positions','out'):p.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if a.toy:
        toy(); return
    assert all((a.ravel,a.model,a.train,a.positions,a.out))
    assert subprocess.check_output(['git','-C',str(a.ravel),'rev-parse','HEAD'],text=True).strip()=='e421fc9e132b3613b1d0020f856d539217fb30ca'
    import sys
    sys.path.insert(0,str(a.ravel/'src'))
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from datasets import Dataset,disable_progress_bar
    from utils.dataset_utils import get_multitask_dataloader,get_label_offset
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    disable_progress_bar()
    def load(path,digest):
        src=path.read_bytes()
        assert hashlib.sha256(src).hexdigest()==digest
        return json.loads(src)
    data=load(a.train,'8834d42f01b5140bf30a99c37c23f1e93d2408a28932b9f04268282b9ad9f3e1')
    pos=load(a.positions,'d7abd91087075debc010408106e6cca4e7148ad2bde4f76842de523e5b547567')
    with (a.model/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='37c9d8d6854b0df312f1a5e688ef9d3ff729081f42d37b892fd95a45df12230c'
    attrs=('Country','Language','Continent')
    by={}
    seen=set()
    seen_prompts=set()
    for attr in attrs:
        rows=[]
        for r in data[attr+'-train']:
            k=(r['input'],r['source_input'])
            if k in seen or k[0]==k[1] or any(x in seen_prompts for x in k) or r['label']==r['inv_label'] or r['split'] not in pos or r['source_split'] not in pos:
                continue
            seen.add(k); seen_prompts.update(k)
            rows.append({**r,'label':'0'+r['label'],'inv_label':'0'+r['inv_label']})
            if len(rows)==12: break
        assert len(rows)==12
        by[attr]=rows
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side='left')
    tok.pad_token=tok.eos_token
    assert get_label_offset(tok)==3
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,
      device_map={'':'cpu'},low_cpu_mem_usage=True,use_safetensors=True).eval()
    block=model.model.layers[14]
    stage0=time.perf_counter()
    def batches(rows,cause):
        for i in range(0,len(rows),4):
            group=rows[i:i+4]
            # Official tokenization. Loader's permutation is disabled by canonical lookup after batching.
            torch.manual_seed(585)
            ds=Dataset.from_list(group)
            b=next(iter(get_multitask_dataloader(ds,tok,batch_size=len(group),prompt_max_length=48,
                 output_max_length=6,cause_tasks={r['split'] for r in group} if cause else set(),first_n=3)))
            yield b
    def prep(ids,mask):
        return dict(input_ids=ids,attention_mask=mask,
            position_ids=model.prepare_inputs_for_generation(input_ids=ids,attention_mask=mask)['position_ids'])
    def vecs(b):
        n=len(b['input'])
        ids=torch.cat((b['input_ids'],b['source_input_ids']))
        mask=torch.cat((b['attention_mask'],b['source_attention_mask']))
        sites=[48+pos[k] for k in b['split']+b['source_split']]
        got=[]
        def capture(_,__,out):
            h=out[0] if isinstance(out,tuple) else out
            got.append(h[torch.arange(2*n),sites].float())
        h=block.register_forward_hook(capture)
        try:
            with torch.no_grad(): model.model(**prep(ids,mask),use_cache=False)
        finally:h.remove()
        assert len(got)==1
        return got[0][n:]-got[0][:n]
    ds={k:np.concatenate([vecs(b).numpy() for b in batches(by[k][:8],k=='Country')]) for k in attrs}
    basis,eig=fit_bases(ds['Country'],np.concatenate([ds[k] for k in attrs[1:]]),8)
    training_feature_seconds=time.perf_counter()-stage0
    def ce(b,delta):
        sites=[48+pos[k] for k in b['split']]
        labels=b['labels'][:,:3]
        target=labels.masked_fill(labels<0,tok.pad_token_id)
        ids=torch.cat((b['input_ids'],target),dim=-1)
        mask=(ids!=tok.pad_token_id).to(b['attention_mask'].dtype)
        def edit(_,__,out):
            h=out[0] if isinstance(out,tuple) else out
            ret=h.clone()
            where=torch.arange(len(h))
            ret[where,sites]=(ret[where,sites].float()+delta).to(h.dtype)
            return (ret,*out[1:]) if isinstance(out,tuple) else ret
        handle=block.register_forward_hook(edit) if delta is not None else None
        try:
            with torch.no_grad(): logits=model(**prep(ids,mask),use_cache=False).logits[:,-4:-1,:].float()
        finally:
            if handle:handle.remove()
        y=labels.masked_fill((labels<0)|(labels==tok.pad_token_id),-100)
        loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').reshape_as(y)
        assert ((y!=-100).sum(-1)>0).all()
        return (loss.sum(-1)/(y!=-100).sum(-1)).tolist()
    rows={}
    for k in attrs:
        items=[]
        for b in batches(by[k][8:12],k=='Country'):
            d=vecs(b)
            native=ce(b,None)
            contrasts={}
            for name,q in basis.items():
                t=torch.from_numpy(q)
                projected=(d@t)@t.T
                raw_norm=projected.norm(dim=-1)
                assert (raw_norm>1e-10).all()
                dose=(d.norm(dim=-1)*.25)
                matched=projected*(dose/raw_norm)[:,None]
                torch.testing.assert_close(matched.norm(dim=-1),dose)
                contrasts[name]=(ce(b,matched),(raw_norm.square()/d.square().sum(-1)).tolist())
            for i,(base,donor) in enumerate(zip(b['input'],b['source_input'])):
                items.append(dict(pair=hashlib.sha256(json.dumps((base,donor),ensure_ascii=False).encode()).hexdigest(),
                    noop_ce=native[i],delta_norm=float(d[i].norm()),matched_dose=float(d[i].norm())*.25, **{n:dict(ce=s[i],energy_share=e[i]) for n,(s,e) in contrasts.items()}))
        rows[k]=items
    fit_hashes={k:[hashlib.sha256(json.dumps((r['input'],r['source_input']),ensure_ascii=False).encode()).hexdigest()
                   for r in by[k][:8]] for k in attrs}
    obj=dict(fit_pair_sha256=fit_hashes,scope='Official training stream only, teacher-forced diagnostic, not generation',
        rank=8,layer=14,fit_pairs_per_attribute=8,diagnostic_pairs_per_attribute=4,
        training_feature_seconds=training_feature_seconds,diagnostic_and_fit_seconds=time.perf_counter()-stage0,
        top_contrast_eigenvalues=eig.tolist(),rows=rows)
    with a.out.open('x') as f: json.dump(obj,f,indent=2,allow_nan=False)
    print(json.dumps(obj))

if __name__=='__main__': main()
