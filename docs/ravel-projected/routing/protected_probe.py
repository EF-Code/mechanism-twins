"""RAVEL train-stream residual routing under predeclared intervention budgets."""
import argparse,json,re,subprocess,sys,time
from pathlib import Path

from route_probe import PIN, FP32, ATTR, allocate, digest, hx, pair, read_inputs

LAYERS=(14,)
ARMS=("no_edit","full14","null8","protect4","half_null8")

def main():
    ar=argparse.ArgumentParser()
    for n in ("ravel","data","model","manifest","out"):ar.add_argument("--"+n,type=Path,required=True)
    ar.add_argument("--threads",type=int,default=3)
    ar.add_argument("--batch",type=int,default=7)
    a=ar.parse_args()
    assert subprocess.check_output(["git","-C",str(a.ravel),"rev-parse","HEAD"],text=True).strip()==PIN
    data,pos=read_inputs(a.data)
    panels,manifest=allocate(data,pos)
    raw=json.dumps(manifest,indent=2,ensure_ascii=False)+"\n"
    if raw!=a.manifest.read_text():raise ValueError("Manifest changed")
    if a.out.exists():raise ValueError("Output already exists")
    expected=FP32
    if digest(a.model/"model.safetensors")!=expected:raise ValueError("Incorrect pinned weights")
    sys.path.insert(0,str(a.ravel/'src'))
    import torch
    from datasets import Dataset,disable_progress_bar
    from transformers import AutoTokenizer,LlamaForCausalLM
    from utils.dataset_utils import get_dataloader,get_label_offset
    from utils.metric_utils import compute_metrics
    disable_progress_bar()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    t=time.monotonic()
    model=LlamaForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.float32,
           device_map={"":"cpu"},use_safetensors=True,low_cpu_mem_usage=True).eval()
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side="left")
    tok.pad_token=tok.eos_token
    assert get_label_offset(tok)==3
    cases=panels["calibration"]; results=[]
    model.requires_grad_(False)
    format_ids={attr:sorted({r["split"] for at,r in cases if at==attr}) for attr in ATTR}
    folds=[[(a,r) for a,r in cases if r["split"]==format_ids[a][f]] for f in range(3)]
    assert [len(f) for f in folds]==[14]*3
    def labels(rows):
        ds=Dataset.from_list([{**d,"label":"0"+d["label"],"inv_label":"0"+d["inv_label"]} for _,d in rows])
        b=next(iter(get_dataloader(ds,tok,len(ds),48,6,first_n=3,shuffle=False)))
        pp=torch.tensor([48+pos[r["split"]] for _,r in rows]); sp=torch.tensor([48+pos[r["source_split"]] for _,r in rows])
        return b,pp,sp
    def hid(o):return o[0] if isinstance(o,tuple) else o
    def restore(h,o):return (h,*o[1:]) if isinstance(o,tuple) else h
    def noop(ids,mask):
        return model.generate(input_ids=ids,attention_mask=mask,do_sample=False,max_new_tokens=3,pad_token_id=tok.pad_token_id)[:,-3:]
    def forward_sites(ids,mask,index):
        cache={}
        handles=[]
        ix=torch.arange(len(ids))
        for layer in LAYERS:
            def capture(_,args,o,ly=layer):
                hs=hid(o)
                cache[ly]=(hs[ix,index].clone(),hs[ix,-1].clone())
            handles.append(model.model.layers[layer].register_forward_hook(capture))
        try:
            pi=mask.long().cumsum(-1)-1; pi.masked_fill_(mask==0,1)
            model(input_ids=ids,attention_mask=mask,position_ids=pi,use_cache=False,logits_to_keep=1)
        finally:
            for h in handles:h.remove()
        return cache
    def gradients(rows, target=False):
        b,pp,_=labels(rows)
        ids,mask=b["input_ids"],b["attention_mask"]
        ix=torch.arange(len(rows))
        gold=b["labels" if target else "base_labels"]
        ok=(gold>=0)&(gold!=tok.pad_token_id)
        assert ok.any(-1).all()
        target_id=gold[ix,ok.long().argmax(-1)]
        holder=[]
        def enable_grad(_,args,o):
            h=hid(o).detach().requires_grad_()
            holder.append(h)
            return restore(h,o)
        handle=model.model.layers[14].register_forward_hook(enable_grad)
        try:
            pi=mask.long().cumsum(-1)-1
            pi.masked_fill_(mask==0,1)
            v=model(input_ids=ids,attention_mask=mask,position_ids=pi,use_cache=False,logits_to_keep=1).logits[:,0,:].float()
            lp=v.log_softmax(-1)
            base=b["base_labels"]
            valid=(base>=0)&(base!=tok.pad_token_id)
            base_id=base[ix,valid.long().argmax(-1)]
            score=lp[ix,target_id]
            if target: score=score-torch.where(base_id==target_id,0.,lp[ix,base_id])
            loss=score.sum()
            assert len(holder)==1
            g,=torch.autograd.grad(loss,holder[0])
            return torch.nn.functional.normalize(g[ix,pp].detach(),dim=-1)
        finally:handle.remove()
    cache_g={};cache_target={};bases={}
    for f,rows in enumerate(folds):
        nuisance=[(a,r) for a,r in rows if a!="Country"]
        cache_g[f]=torch.cat([gradients(nuisance[i:i+a.batch]) for i in range(0,len(nuisance),a.batch)])
        cache_target[f]=gradients([(at,r) for at,r in rows if at=="Country"],True)
        print("grad fold",f,list(cache_g[f].shape),round(time.monotonic()-t,2),flush=True)
    for f in range(3):
        g=torch.cat([cache_g[k] for k in range(3) if k!=f]); assert g.shape[0]==20
        tgt=torch.cat([cache_target[k] for k in range(3) if k!=f]); assert tgt.shape[0]==8
        q=torch.linalg.svd(g,full_matrices=False).Vh[:8].T
        prot=torch.linalg.svd(tgt,full_matrices=False).Vh[:4].T
        nuisance=g-(g@prot)@prot.T
        qp=torch.linalg.svd(nuisance,full_matrices=False).Vh[:8].T
        assert (qp.T@prot).abs().max()<1e-5
        bases[f]=(q,qp,prot)
    def deltas(direction,f):
        q,qp,prot=bases[f]
        rem=(direction@q)@q.T
        unprotected=direction-rem
        pr=(direction@qp)@qp.T
        protected=direction-pr
        assert (pr@prot).abs().max()<1e-4
        norm=unprotected.norm(dim=-1,keepdim=True)
        normed=lambda v:v/v.norm(dim=-1,keepdim=True).clamp_min(1e-9)*norm
        return dict(full14=direction,null8=unprotected,protect4=normed(protected),half_null8=normed(direction-0.5*rem))
    def batchrun(rows,f):
        b,pp,sp=labels(rows)
        ix=torch.arange(len(rows))
        bi=b["input_ids"];bm=b["attention_mask"]; si=b["source_input_ids"]; sm=b["source_attention_mask"]
        assert bm[ix,pp].all() and sm[ix,sp].all()
        base=forward_sites(bi,bm,pp); src=forward_sites(si,sm,sp)
        direction=src[14][0].float()-base[14][0].float()
        edits=deltas(direction,f)
        plan=dict(no_edit={},**{k:{14:(pp,v)} for k,v in edits.items()})
        answers={}; applied={}
        for arm in ARMS:
            handles=[]; hooks=[]
            for ly,(index,delta) in plan[arm].items():
                def edit(_,args,o,ly=ly,index=index,delta=delta):
                    h=hid(o)
                    if h.shape[1]!=48:return o
                    hooks.append(ly)
                    h=h.clone(); h[ix,index]=(h[ix,index].float()+delta).to(h.dtype)
                    return restore(h,o)
                handles.append(model.model.layers[ly].register_forward_hook(edit))
            try: answers[arm]=noop(bi,bm)
            finally:
                for handle in handles:handle.remove()
            if hooks!=sorted(plan[arm]):raise ValueError((arm,hooks))
            applied[arm]=sum(x[1].square().sum(dim=-1) for x in plan[arm].values()).sqrt().tolist() if plan[arm] else [0.]*len(rows)
        for k in ("protect4","half_null8"):
            assert torch.allclose(torch.tensor(applied["null8"]),torch.tensor(applied[k]),rtol=1e-5)
        # Exact native whole-vector transplant check on the same prompts at layer 14.
        hooks=[]
        def whole(_,args,o):
            hh=hid(o)
            if hh.shape[1]!=48:return o
            hooks.append(1); hh=hh.clone();hh[ix,pp]=src[14][0]
            return restore(hh,o)
        h=model.model.layers[14].register_forward_hook(whole)
        try: exact=noop(bi,bm)
        finally:h.remove()
        assert hooks==[1] and torch.equal(exact,answers["full14"]), "anchor absent exact transplant parity"
        for j,(attr,r) in enumerate(rows):
            lab=b["labels" if attr=="Country" else "base_labels"][j:j+1]
            assert ((lab>=0)&(lab!=tok.pad_token_id)).any()
            scores={arm:compute_metrics([pred[j:j+1]],[lab],tok.pad_token_id,last_n_tokens=3)["accuracy"] for arm,pred in answers.items()}
            results.append(dict(fold=f,attr=attr,pair_sha=pair(r),template=r["split"],target=lab[0].tolist(),
                         ids={k:v[j].tolist() for k,v in answers.items()},correct=scores,dose={k:v[j] for k,v in applied.items()}))
    identity=[]
    def echo(rows,f,template):
        left,right=template.split("{}")
        def prompt(key):
            names=[r[key] for _,r in rows]
            ts=[left+n+right for n in names]
            batch=tok(ts,return_offsets_mapping=True,return_tensors="pt",
                      padding="max_length",max_length=48,truncation=True)
            ends=[]
            for n,offsets in zip(names,batch["offset_mapping"]):
                inds=[i for i,(a,b) in enumerate(offsets.tolist())
                      if a<len(left)+len(n) and b>len(left)]
                assert inds,n
                ends.append(inds[-1])
            return batch["input_ids"],batch["attention_mask"],torch.tensor(ends),names
        bi,bm,pp,names=prompt("entity")
        si,sm,sp,donors=prompt("source_entity")
        base=forward_sites(bi,bm,pp)
        src=forward_sites(si,sm,sp)
        edits=deltas(src[14][0]-base[14][0],f)
        ix=torch.arange(len(rows))
        def matches(got,name):
            # A case-insensitive city prefix ending at a word boundary, not a substring.
            return bool(re.match(r"^\W*"+re.escape(name.casefold())+r"(?![\w-])",got.casefold()))
        outcomes={}
        for arm in ARMS:
            hooks=[]
            def edit(_,args,o):
                hs=hid(o)
                if hs.shape[1]!=48:return o
                hooks.append(1)
                hs=hs.clone()
                hs[ix,pp]+=edits[arm]
                return restore(hs,o)
            handle=None if arm=="no_edit" else model.model.layers[14].register_forward_hook(edit)
            try:
                gen=model.generate(input_ids=bi,attention_mask=bm,do_sample=False,
                                   max_new_tokens=6,pad_token_id=tok.pad_token_id)[:,48:]
            finally:
                if handle:handle.remove()
            assert hooks==([] if arm=="no_edit" else [1])
            outcomes[arm]=tok.batch_decode(gen,skip_special_tokens=True)
        for j,(_,r) in enumerate(rows):
            lines={k:v[j] for k,v in outcomes.items()}
            identity.append(dict(pair_sha=pair(r),fold=f,template=template,recipient=names[j],donor=donors[j],outputs=lines,
                      retains={k:matches(v,names[j]) for k,v in lines.items()},
                      copies_donor={k:matches(v,donors[j]) for k,v in lines.items()}))
    with torch.inference_mode():
        for f,rows in enumerate(folds):
            for start in range(0,len(rows),a.batch):
                batchrun(rows[start:start+a.batch],f)
                print(len(results),"/",len(cases),"seconds",round(time.monotonic()-t,2),flush=True)
        for f,rows in enumerate(folds):
            for template in ("City: {}\nCity:", "City: {}\nThe city named above is"):
                echo([(at,r) for at,r in rows if at=="Country"],f,template)
            print("identity fold",f,round(time.monotonic()-t,2),flush=True)
    summary={arm:{attr:sum(r["correct"][arm] for r in results if r["attr"]==attr) for attr in ATTR} for arm in ARMS}
    with a.out.open("x") as f:json.dump(dict(scope="cross-fitted diagnostic on the previously-scored public train calibration panel; reserve unopened",pin=PIN,precision="fp32",model_sha=expected,manifest_sha=hx(raw.encode()),
           rows=results,summary=summary,identity=identity,seconds=time.monotonic()-t),f,indent=2)
    print(summary,flush=True)
if __name__=="__main__":main()
