"""RAVEL train-stream residual routing under predeclared intervention budgets."""
import argparse,collections,hashlib,json,math,subprocess,sys,time
from pathlib import Path

PIN="e421fc9e132b3613b1d0020f856d539217fb30ca"
DIGESTS={"train.json":"8834d42f01b5140bf30a99c37c23f1e93d2408a28932b9f04268282b9ad9f3e1",
         "positions.json":"d7abd91087075debc010408106e6cca4e7148ad2bde4f76842de523e5b547567"}
MODEL="37c9d8d6854b0df312f1a5e688ef9d3ff729081f42d37b892fd95a45df12230c"
FP32="9dc1c1a8c6b29e153dea7aaf2ed6c4d242163489add0e7c14c23889745437be4"
ATTR=("Country","Language","Continent","Latitude","Longitude","Timezone")
LAYERS=(6,10,14,18)
ARMS=("no_edit","zero14","entity6","entity10","entity14","entity18","spread10_14_18","readout18")
ANCHOR=14
TEMPLATES=3
RNG_KEY="MT-RAVEL-residual-routing-v1"
def hx(x): return hashlib.sha256(x).hexdigest()
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,"sha256").hexdigest()
def stable(k):return hx((RNG_KEY+k).encode())
def pair(r):return hx(json.dumps((r["input"],r["source_input"]),ensure_ascii=False).encode())
def read_inputs(p):
    out={}
    for n,expected in DIGESTS.items():
        raw=(p/n).read_bytes()
        if hx(raw)!=expected:raise ValueError(f"Wrong public RAVEL asset {n}")
        out[n]=json.loads(raw)
    return out["train.json"],out["positions.json"]
def allocate(data,pos):
    pools={}
    # Exclude entities, prompts and pairs from the full 400-row prefix
    # of every attribute. Prior training-stream runs used those prefixes
    # or the original validation/test files (never read those here).
    excluded_prompt=set();excluded_entity=set()
    for a in ATTR:
        seen={}
        for r in data[a+"-train"]:
            if r["label"]!=r["inv_label"] and {r["split"],r["source_split"]}<=pos.keys():
                seen.setdefault(pair(r),r)
        rows=list(seen.values())
        pools[a]=rows[400:]
        for r in rows[:400]:
            excluded_prompt.update((r["input"],r["source_input"]))
            excluded_entity.update((r["entity"],r["source_entity"]))
    # Keep base-format holdout fixed and global prompt/entity disjointness.
    # The original train file can have broad entity reuse in the prefix;
    # require exact prompt disjointness from it, not unseen model entities.
    new_prompt=set(excluded_prompt); new_entity=set()
    selected={k:[] for k in ("calibration","reserve")}
    for k in selected:
        for a in ATTR:
            groups=sorted({r["split"] for r in pools[a]},key=stable)
            fmt=groups[:TEMPLATES] if k=="calibration" else groups[TEMPLATES:]
            if len(fmt)<2:raise ValueError(a)
            for g in fmt[:TEMPLATES] if k=="calibration" else fmt[:2]:
                count=0;n=4 if a=="Country" else 2
                for r in sorted((r for r in pools[a] if r["split"]==g),key=lambda r:stable(pair(r))):
                    ps={r["input"],r["source_input"]}; es={r["entity"],r["source_entity"]}
                    if len(es)!=2 or len(ps)!=2 or ps&new_prompt or es&new_entity:continue
                    selected[k].append((a,r));new_prompt.update(ps);new_entity.update(es);count+=1
                    if count==n:break
                if count!=n:raise ValueError((a,g,k,count))
    fa=lambda x:[dict(attribute=a,base_format=r["split"],donor_format=r["source_split"],pair_sha=pair(r)) for a,r in x]
    manifest={k:fa(v) for k,v in selected.items()}
    manifest["rules"]=dict(data="public official train only",prefix_exact_prompt_exclusion=400,unique_entities_across_panels=True,
                            base_formats_disjoint_per_attribute=True,calibration_arms=ARMS,reserve_closed=True)
    return selected,manifest

def main():
    ar=argparse.ArgumentParser()
    for n in ("ravel","data","model","manifest","out"):ar.add_argument("--"+n,type=Path,required=True)
    ar.add_argument("--lock",action="store_true")
    ar.add_argument("--precision",choices=("bf16","fp32"),default="bf16")
    ar.add_argument("--threads",type=int,default=3)
    ar.add_argument("--batch",type=int,default=7)
    a=ar.parse_args()
    assert subprocess.check_output(["git","-C",str(a.ravel),"rev-parse","HEAD"],text=True).strip()==PIN
    data,pos=read_inputs(a.data)
    panels,manifest=allocate(data,pos)
    raw=json.dumps(manifest,indent=2,ensure_ascii=False)+"\n"
    if a.lock:
        with a.manifest.open("x") as f:f.write(raw)
        print({x:len(y) for x,y in panels.items()},hx(raw.encode()),flush=True)
        return
    if raw!=a.manifest.read_text():raise ValueError("Manifest changed")
    if a.out.exists():raise ValueError("Output already exists")
    expected=MODEL if a.precision=="bf16" else FP32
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
    model=LlamaForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16 if a.precision=="bf16" else torch.float32,
           device_map={"":"cpu"},use_safetensors=True,low_cpu_mem_usage=True).eval()
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side="left")
    tok.pad_token=tok.eos_token
    assert get_label_offset(tok)==3
    cases=panels["calibration"]; results=[]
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
    def batchrun(rows):
        ds=Dataset.from_list([{**d,"label":"0"+d["label"],"inv_label":"0"+d["inv_label"]} for _,d in rows])
        b=next(iter(get_dataloader(ds,tok,len(ds),48,6,first_n=3,shuffle=False)))
        ix=torch.arange(len(rows)); pp=torch.tensor([48+pos[r["split"]] for _,r in rows]); sp=torch.tensor([48+pos[r["source_split"]] for _,r in rows])
        assert b["attention_mask"][ix,pp].all() and b["source_attention_mask"][ix,sp].all()
        bi=b["input_ids"];bm=b["attention_mask"]; si=b["source_input_ids"]; sm=b["source_attention_mask"]
        base=forward_sites(bi,bm,pp); src=forward_sites(si,sm,sp)
        direction={ly:src[ly][0].float()-base[ly][0].float() for ly in LAYERS}
        end=src[18][1].float()-base[18][1].float()
        norm=torch.linalg.vector_norm(direction[ANCHOR],dim=-1,keepdim=True)
        def normed(v):return (v/torch.linalg.vector_norm(v,dim=-1,keepdim=True).clamp_min(1e-9))*norm
        plan=dict(no_edit={},zero14={14:(pp,torch.zeros_like(direction[14]))},
                  **{f"entity{ly}":{ly:(pp,normed(direction[ly]))} for ly in LAYERS},
                  spread10_14_18={ly:(pp,normed(direction[ly])/math.sqrt(3)) for ly in (10,14,18)},
                  readout18={18:(torch.full_like(pp,47),normed(end))})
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
        assert torch.equal(answers["zero14"],answers["no_edit"])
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
        assert hooks==[1] and torch.equal(exact,answers["entity14"]), "anchor absent exact transplant parity"
        for j,(attr,r) in enumerate(rows):
            lab=b["labels" if attr=="Country" else "base_labels"][j:j+1]
            assert ((lab>=0)&(lab!=tok.pad_token_id)).any()
            scores={arm:compute_metrics([pred[j:j+1]],[lab],tok.pad_token_id,last_n_tokens=3)["accuracy"] for arm,pred in answers.items()}
            results.append(dict(attr=attr,pair_sha=pair(r),template=r["split"],target=lab[0].tolist(),
                         ids={k:v[j].tolist() for k,v in answers.items()},correct=scores,dose={k:v[j] for k,v in applied.items()}))
    with torch.inference_mode():
        for start in range(0,len(cases),a.batch):
            batchrun(cases[start:start+a.batch])
            print(len(results),"/",len(cases),"seconds",round(time.monotonic()-t,2),flush=True)
    summary={arm:{attr:sum(r["correct"][arm] for r in results if r["attr"]==attr) for attr in ATTR} for arm in ARMS}
    with a.out.open("x") as f:json.dump(dict(scope="train-stream calibration only",pin=PIN,precision=a.precision,model_sha=expected,manifest_sha=hx(raw.encode()),
           rows=results,summary=summary,seconds=time.monotonic()-t),f,indent=2)
    print(summary,flush=True)
if __name__=="__main__":main()
