
"""Fixed-budget city-name objective ablation on TinyLlama RAVEL."""
import argparse, hashlib, json, math, re, sys, time
from pathlib import Path

from route_probe import ATTR, FP32, allocate, digest, hx, pair, read_inputs

ARMS = ("mdas8", "complement8", "city_complement8")
STEPS = 8
CITY = "City: {}\nCity:"
DOSE = 0.985
RANK = 8

def plan(data, positions):
    panels, _ = allocate(data, positions)
    blocked = {r[k] for rows in panels.values() for _, r in rows
               for k in ("entity", "source_entity")}
    picked = {a: [] for a in ATTR}
    def ranking(r):
        return hx(("city-training-20261221-v1:"+pair(r)).encode())
    used=set()
    for attr in ATTR:
        for r in sorted(data[attr+"-train"], key=ranking):
            names={r["entity"],r["source_entity"]}
            if (len(names)!=2 or names&blocked or pair(r) in used or r["label"]==r["inv_label"]
                or not {r["split"],r["source_split"]}<=positions.keys()):
                continue
            picked[attr].append(r)
            used.add(pair(r))
            if len(picked[attr])==(16 if attr=="Country" else 6): break
        assert len(picked[attr])==(16 if attr=="Country" else 6),(attr,len(picked[attr]))
    return panels["calibration"],picked

def main():
    p=argparse.ArgumentParser()
    for arg in ("ravel","data","model","manifest","out"):
        p.add_argument("--"+arg,required=True,type=Path)
    p.add_argument("--lock",action="store_true")
    p.add_argument("--threads",type=int,default=7)
    a=p.parse_args()
    data,positions=read_inputs(a.data)
    dev,train=plan(data,positions)
    lock=dict(train={k:[pair(r) for r in v] for k,v in train.items()},
              diagnostic=[pair(r) for _,r in dev],steps=STEPS,arms=ARMS,
              rank=RANK, lr=0.008, dose=DOSE, city_weight=1.0)
    raw=json.dumps(lock,indent=2)+"\n"
    if a.lock:
        with a.manifest.open("x") as f:f.write(raw)
        print(hx(raw.encode()));return
    assert a.manifest.read_text()==raw and not a.out.exists()
    assert digest(a.model/"model.safetensors")==FP32
    sys.path.insert(0,str(a.ravel/"src"))
    import torch
    import torch.nn.functional as F
    from datasets import Dataset,disable_progress_bar
    from transformers import AutoTokenizer,LlamaForCausalLM
    from utils.dataset_utils import get_dataloader
    disable_progress_bar()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    t=time.monotonic()
    model=LlamaForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.float32,
         device_map={"":"cpu"},use_safetensors=True,low_cpu_mem_usage=True).eval().requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side="left")
    tok.pad_token=tok.eos_token
    assert tok.pad_token_id==2
    layer=model.model.layers[14]

    def model_in(ids, mask):
        pos=mask.long().cumsum(-1)-1
        pos.masked_fill_(mask==0,1)
        return model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,
                     logits_to_keep=1).logits[:,0,:].float()
    def hidden(o):return o[0] if isinstance(o,tuple) else o
    def wrap(o,h):return (h,*o[1:]) if isinstance(o,tuple) else h

    def components(spec):
        bi,bm,pp,si,sm,sp,gold=spec
        ix=torch.arange(len(pp))
        assert bm[ix,pp].all() and sm[ix,sp].all()
        z=[]
        ids=torch.cat([bi,si]); mask=torch.cat([bm,sm])
        def read(_,args,o):
            z.append(hidden(o)[torch.arange(len(ids)),torch.cat([pp,sp])].clone())
        handle=layer.register_forward_hook(read)
        try:
            with torch.no_grad(): base=model_in(ids,mask)[:len(pp)].clone()
        finally:handle.remove()
        assert len(z)==1
        return tuple(spec),z[0][len(pp):]-z[0][:len(pp)],base

    def facts(rows):
        ds=Dataset.from_list([{**d,"label":"0"+d["label"],"inv_label":"0"+d["inv_label"]} for _,d in rows])
        b=next(iter(get_dataloader(ds,tok,len(ds),48,6,first_n=3,shuffle=False)))
        pp=torch.tensor([48+positions[r["split"]] for _,r in rows])
        sp=torch.tensor([48+positions[r["source_split"]] for _,r in rows])
        gold=torch.stack([b["labels" if attr=="Country" else "base_labels"][i] for i,(attr,_) in enumerate(rows)])
        return (b["input_ids"],b["attention_mask"],pp,b["source_input_ids"],b["source_attention_mask"],sp,gold)

    def cities(rows):
        def format_(key):
            names=[r[key] for _,r in rows]
            b=tok([CITY.format(n) for n in names],return_offsets_mapping=True,return_tensors="pt",
                  padding="max_length",max_length=48,truncation=True)
            ix=[]
            for n,offset in zip(names,b["offset_mapping"].tolist()):
                idx=[i for i,(l,h) in enumerate(offset) if l<6+len(n) and h>6]
                assert idx,n
                ix.append(idx[-1])
            return b["input_ids"],b["attention_mask"],torch.tensor(ix),names
        bi,bm,pp,names=format_("entity")
        si,sm,sp,donors=format_("source_entity")
        ids=[]
        for n in names:
            prefix=CITY.format(n)
            shorter=tok.encode(prefix)
            longer=tok.encode(prefix+" "+n)
            assert longer[:len(shorter)]==shorter and len(longer)>len(shorter),n
            ids.append(longer[len(shorter)])
        return (bi,bm,pp,si,sm,sp,torch.tensor(ids)[:,None]),names,donors

    def transform(d, basis, arm):
        proj=(d@basis)@basis.T
        if arm=="mdas8":return proj
        v=d-proj
        return DOSE*d.norm(dim=-1,keepdim=True)*F.normalize(v,dim=-1)

    def run(spec,delta,greedy=0):
        bi,bm,pp,*_=spec
        calls=[]
        def edit(_,args,o):
            h=hidden(o)
            if h.shape[1]!=48:return o
            calls.append(1)
            h=h.clone()
            ix=torch.arange(len(pp))
            h[ix,pp]=h[ix,pp]+delta
            return wrap(o,h)
        handle=None if delta is None else layer.register_forward_hook(edit)
        try:
            if greedy:
                ids=model.generate(input_ids=bi,attention_mask=bm,do_sample=False,
                                   max_new_tokens=greedy,pad_token_id=tok.pad_token_id)[:,48:]
                if ids.shape[1]<greedy:ids=F.pad(ids,(0,greedy-ids.shape[1]),value=tok.pad_token_id)
                return ids
            return model_in(bi,bm)
        finally:
            if handle:handle.remove()
            assert calls==([] if delta is None else [1]),calls

    nuisance=[(attr,r) for j in range(6) for attr in ATTR[1:] for r in train[attr][j:j+1]]
    batches=[]
    for step in range(STEPS):
        target=[("Country",r) for r in train["Country"][2*step:2*step+2]]
        keep=[nuisance[(4*step+i)%len(nuisance)] for i in range(4)]
        f=facts(target+keep)
        c,_,_=cities(target)
        bat=tuple(torch.cat((u,v if i!=6 else F.pad(v,(0,2),value=-100))) for i,(u,v) in enumerate(zip(f,c)))
        batches.append(components(bat))
        print("cached development batch",step+1,round(time.monotonic()-t,1),flush=True)
    directions=torch.cat([d[:6] for _,d,_ in batches])
    start=torch.linalg.svd(directions,full_matrices=False).Vh[:RANK].T.contiguous()
    fit={}
    history={}
    for arm in ARMS:
        w=torch.nn.Parameter(start.clone())
        opt=torch.optim.Adam([w],lr=0.008)
        hist=[]
        for step,(spec,d,base) in enumerate(batches):
            basis=torch.linalg.qr(w,mode="reduced").Q
            delta=transform(d,basis,arm)
            logits=run(spec,delta)
            labels=spec[-1]
            first=((labels>=0)&(labels!=2)).long().argmax(-1)
            gold=labels[torch.arange(len(labels)),first]
            assert gold.min()>=0
            ce=F.cross_entropy(logits,gold,reduction="none")
            main=0.5*(ce[:2].mean()+ce[2:6].mean())
            qualified=(base[6:].argmax(-1)==gold[6:]).float()
            idloss=(ce[6:]*qualified).sum()/qualified.sum().clamp_min(1.0)
            loss=main+(idloss if arm=="city_complement8" else 0.*idloss)
            opt.zero_grad()
            loss.backward()
            opt.step()
            hist.append(dict(main=float(main.detach()),city=float(idloss.detach()),
                 qualified=int(qualified.sum()),gradient=float(w.grad.norm()),mean_dose=float(delta.detach().norm(dim=-1).mean())))
            assert math.isfinite(float(loss.detach())) and all(math.isfinite(x) for x in hist[-1].values())
            print("fit",arm,step+1,hist[-1],round(time.monotonic()-t,1),flush=True)
        fit[arm]=torch.linalg.qr(w.detach(),mode="reduced").Q
        history[arm]=hist

    ROWARMS=("no_edit","full14",*ARMS)
    def edit_for(d,arm):
        if arm=="no_edit":return None
        if arm=="full14":return d
        return transform(d,fit[arm],arm)
    results=[]
    identity=[]
    with torch.no_grad():
        for i in range(0,len(dev),7):
            rows=dev[i:i+7]
            spec,d,_=components(facts(rows))
            edits={arm:edit_for(d,arm) for arm in ROWARMS}
            pp={arm:run(spec,delta,3).tolist() for arm,delta in edits.items()}
            for j,(attr,row) in enumerate(rows):
                gold=spec[-1][j].tolist()
                assert any(x>=0 and x!=2 for x in gold)
                outcome={arm:all(x==y or x<0 or x==2 for x,y in zip(gold,ids[j],strict=True)) for arm,ids in pp.items()}
                results.append(dict(pair_sha=pair(row),attr=attr,gold=gold,ok=outcome,
                                    ids={arm:v[j] for arm,v in pp.items()},
                                    doses={arm:(0. if v is None else float(v[j].norm())) for arm,v in edits.items()}))
            print("fact score",len(results),round(time.monotonic()-t,1),flush=True)
        c=[(k,r) for k,r in dev if k=="Country"]
        def starts(text,n):
            return bool(re.match(r"^\W*"+re.escape(n.casefold())+r"(?![\w-])",text.casefold()))
        for i in range(0,len(c),6):
            rows=c[i:i+6]
            inputs,names,donors=cities(rows)
            spec,d,_=components(inputs)
            pp={arm:tok.batch_decode(run(spec,edit_for(d,arm),6),skip_special_tokens=True) for arm in ROWARMS}
            for j,(_,row) in enumerate(rows):
                outputs={arm:v[j] for arm,v in pp.items()}
                identity.append(dict(pair_sha=pair(row),names=[names[j],donors[j]],outputs=outputs,
                                     recipient={arm:starts(x,names[j]) for arm,x in outputs.items()},
                                     donor={arm:starts(x,donors[j]) for arm,x in outputs.items()}))
    with a.out.open("x") as f: json.dump(dict(receipt="known diagnostic, not frontier",
        model_sha=FP32,manifest_sha=hx(raw.encode()),fit=history,rows=results,identity=identity,
        seconds=time.monotonic()-t),f,indent=2)
if __name__=="__main__":main()
