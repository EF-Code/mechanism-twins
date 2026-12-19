"""Check gather/scatter parity across donor batch packing, without real weights."""
import argparse,importlib.metadata,json,sys
from pathlib import Path
import torch
from row_donor_lru import FrozenDonorRowLRU
import pyvene as pv
from transformers import LlamaConfig,LlamaForCausalLM

a=argparse.ArgumentParser()
a.add_argument('--ravel',type=Path,required=True)
a.add_argument('--output',type=Path,required=True)
o=a.parse_args()
sys.path.insert(0,str(o.ravel.resolve()/'src'))
from methods.distributed_alignment_search import LowRankRotatedSpaceIntervention

torch.set_num_threads(1);torch.set_num_interop_threads(1)

def run(dtype):
    torch.manual_seed(654)
    m=LlamaForCausalLM(LlamaConfig(vocab_size=64,hidden_size=64,
              num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,
              intermediate_size=128,max_position_embeddings=64,pad_token_id=0,
              eos_token_id=63,bos_token_id=1)).eval().to(dtype)
    cfg=pv.IntervenableConfig(model_type=type(m),
        representations=[pv.RepresentationConfig(1,'block_output','pos',1,8)],
        intervention_types=LowRankRotatedSpaceIntervention)
    x=pv.IntervenableModel(cfg,m);x.disable_model_gradients()
    hook=m.model.layers[1]
    params=[p for p in x.parameters() if p.requires_grad]
    assert params and not any(p.requires_grad for p in m.parameters())
    def preparation(pads):
        ids=torch.randint(2,62,(len(pads),18))
        mask=torch.ones_like(ids)
        for i,left in enumerate(pads):
            ids[i,:left]=0;mask[i,:left]=0
        pos=m.prepare_inputs_for_generation(input_ids=ids,attention_mask=mask)['position_ids']
        return {'input_ids':ids,'attention_mask':mask,'position_ids':pos}
    donors=preparation([1,3,2,0,4,1,5,2])
    bases=preparation([4,2,0,1,2,1,3,0])
    donor_positions=[6,8,11,5,9,4,14,8]
    base_positions=[9,11,7,6,12,8,11,14]
    version=lambda:tuple((id(t),t._version,str(t.dtype),str(t.device)) for t in (*m.parameters(),*m.buffers()))
    scope=version()
    store={}
    def select(d,idx):
        return {k:v[idx] for k,v in d.items()}
    def row_key(d,h,i):
        # Numerical use is presently admitted only across equal row layouts
        # with the verified model/site/precision; no re-tokenizing on a hit.
        assert set(d)=={'input_ids','attention_mask','position_ids'}
        return (int(h[i]),tuple((k,str(v.dtype),tuple(v[i].shape),v[i].contiguous().numpy().tobytes())
                              for k,v in sorted(d.items())))
    def capture(d, locations):
        captured=[]
        def grab(_,__,out):
            h=out[0] if isinstance(out,tuple) else out
            captured.append(h[torch.arange(len(locations)),locations].unsqueeze(1).detach().clone())
        h=hook.register_forward_hook(grab)
        try:
            with torch.no_grad():m.model(**d,use_cache=False)
        finally:h.remove()
        assert len(captured)==1
        return captured[0]
    # Two original, disjoint companion batches; keep row embeddings unrotated.
    for ids in ([0,1,2,3],[4,5,6,7]):
        d=select(donors,ids);h=[donor_positions[i] for i in ids]
        for i,t in enumerate(capture(d,h)):
            key=row_key(d,h,i)
            assert key not in store
            store[key]=t
    def lookup(d,h,*,allow_smaller_trial=False):
        if any(v.ndim!=2 or v.shape[1]!=18 for v in d.values()):
            raise ValueError('padded layout changed')
        if len(h)!=4 and not allow_smaller_trial:
            raise ValueError('batch shape changed')
        if version()!=scope or m.training or hook.training:
            raise ValueError('cache scope changed')
        return torch.stack([store[row_key(d,h,i)] for i in range(len(h))])
    def delta(u,v):
        return float((u.float()-v.float()).abs().max().detach())
    def call(b,d,sp,bp,source_tensor=None,weight=None):
        right=[[[p] for p in bp]]
        if source_tensor is None:
            y=x(b,[d],{'sources->base':([[[p] for p in sp]],right)})[1].logits
        else:
            y=x(b,unit_locations={'sources->base':(None,right)},
                source_representations={x.sorted_keys[0]:source_tensor})[1].logits
        # Weighted row loss makes correct row alignment observable.
        loss=(y.float().square().flatten(1).mean(1)*weight).mean()
        return y.detach(),tuple(t.detach() for t in torch.autograd.grad(loss,params))
    cases={}
    for name,ids,bids in (
        ('pure_permutation',[3,1,0,2],[3,1,0,2]),
        ('mixed_companions',[7,0,4,2],[7,0,4,2]),
        ('mixed_duplicate_donor',[6,1,6,0],[2,1,6,0]),
        ('smaller_prefix_negative_stress',[7,0],[7,0])):
        d=select(donors,ids);b=select(bases,bids)
        sp=[donor_positions[i] for i in ids];bp=[base_positions[i] for i in bids]
        weights=torch.tensor([1.+i/8 for i in bids])
        old=lookup(d,sp,allow_smaller_trial=name=='smaller_prefix_negative_stress')
        new=capture(d,sp)
        ordinary,og=call(b,d,sp,bp,weight=weights)
        assert any(torch.count_nonzero(v)>0 and torch.isfinite(v).all() for v in og)
        cached,cg=call(b,d,sp,bp,old,weights)
        fresh,fg=call(b,d,sp,bp,new,weights)
        # Align actual result rows to base identities after this permutation.
        align=torch.argsort(torch.tensor(bids))
        wrong,_=call(b,d,sp,bp,old.roll(1,0),weights)
        assert delta(wrong,ordinary)>0
        cases[name]={'wrong_donor_delta':delta(wrong,ordinary),'donor_order':ids,'base_order':bids,
            'captured_donor_delta':delta(old,new),
            'row_cache_logit_delta':delta(cached[align],ordinary[align]),
            'row_cache_grad_delta':max(delta(i,j) for i,j in zip(cg,og)),
            'fresh_batch_logit_delta':delta(fresh[align],ordinary[align]),
            'fresh_batch_grad_delta':max(delta(i,j) for i,j in zip(fg,og))}
        # A fresh same-batch replay isolates gather/scatter/ABI from donor
        # numerical drift introduced by changed companions or batch size.
        assert cases[name]['fresh_batch_logit_delta']==cases[name]['fresh_batch_grad_delta']==0
    # Genuine partial misses both ways: preload only one companion panel,
    # then request the same exact mixed batch. Full target-batch capture is
    # mandatory and never stitches the cached panel to new source rows.
    targets=[7,0,4,2]
    d=select(donors,targets); b=select(bases,targets)
    sp=[donor_positions[i] for i in targets]; bp=[base_positions[i] for i in targets]
    weights=torch.tensor([1.+i/8 for i in targets])
    native,ng=call(b,d,sp,bp,weight=weights)
    cache_results=[]
    for oldest in ([0,1,2,3],[4,5,6,7]):
        caps=[]
        def watched(src,loc):
            caps.append(tuple(src['input_ids'].shape))
            return capture(src,loc)
        real_scope=('toy-frozen',dtype,1,scope)
        c=FrozenDonorRowLRU(torch,signature=real_scope,batch_size=4,prompt_width=18,
                           hidden_size=64,dtype=dtype,capacity=4)
        first=select(donors,oldest); pos=[donor_positions[i] for i in oldest]
        _, cold=c.acquire(first,pos,signature=real_scope,capture=watched)
        assert cold['hits']==0 and cold['mode']=='whole_batch_miss'
        rep, miss=c.acquire(d,sp,signature=real_scope,capture=watched)
        assert miss=={'mode':'whole_batch_miss','hits':2,'captures':1}
        assert caps==[(4,18),(4,18)] and len(c.entries)==4
        current,gg=call(b,d,sp,bp,rep,weights)
        assert delta(native,current)==0 and max(delta(u,v) for u,v in zip(ng,gg))==0
        # All rows remain after deterministic eviction of older companion rows.
        rep2, hit=c.acquire(d,sp,signature=real_scope,capture=watched)
        assert hit=={'mode':'all_hit','hits':4,'captures':0}
        assert len(caps)==2 and torch.equal(rep,rep2)
        state_store=list(c.entries); key=state_store[0]
        returned=rep2.clone();rep2.zero_()
        assert torch.equal(c.entries[key],returned[0])
        cache_results.append({'preloaded_panel':oldest,'partial_miss':miss,'warm':hit,'capture_shapes':caps,
                              'logit_error':0.,'gradient_error':0.})
    off=FrozenDonorRowLRU(torch,signature=(),batch_size=4,prompt_width=18,
                         hidden_size=64,dtype=dtype)
    assert off.acquire(d,sp,signature=(),capture=lambda *_: 1/0)==(None,{'mode':'disabled','hits':0,'captures':0})
    # A bogus finite reference is rejected on a hit-containing miss rather
    # than silently mixing drifted cache state with a new source capture.
    check=FrozenDonorRowLRU(torch,signature=(),batch_size=4,prompt_width=18,hidden_size=64,dtype=dtype,capacity=3000)
    check.acquire(select(donors,[0,1,2,3]),donor_positions[:4],signature=(),capture=capture)
    try:check.acquire(d,sp,signature=(),capture=lambda s,h:capture(s,h)+10)
    except ValueError:assert not check.entries
    else:raise AssertionError('changed activation under identical source key silently admitted')
    cases['cache_state_machine']=cache_results
    d=select(donors,[0,1,2,3]);h=donor_positions[:4]
    for field in ('input_ids','attention_mask','position_ids','physical_hook'):
        bad={k:v.clone() for k,v in d.items()}; target=list(h)
        if field=='physical_hook': target[0]+=1
        else: bad[field][0,1]+=1
        try:lookup(bad,target)
        except KeyError:pass
        else:raise AssertionError(f'{field} change was not rejected')
    for bad,loc in (({k:v[:,:17] for k,v in d.items()},h),
                    ({k:v[:2] for k,v in d.items()},h[:2])):
        try:lookup(bad,loc)
        except ValueError:pass
        else:raise AssertionError('changed batch or padding width was not rejected')
    # Model/site version changes fail closed independently of row keys.
    with torch.no_grad():next(m.parameters()).add_(0)
    try:lookup(d,h)
    except ValueError:pass
    else:raise AssertionError('changed model version was not rejected')
    return cases

result={'scope':'random local Llama + native pyvene + original RAVEL intervention; no real model loaded',
        'cases':{str(dtype):run(dtype) for dtype in (torch.float32,torch.bfloat16)},
        'torch':torch.__version__,'pyvene':importlib.metadata.version('pyvene'),
        'transformers':importlib.metadata.version('transformers'),
        'guards_reject':['input_ids','attention_mask','position_ids','physical_hook','batch_shape','padding_width','model_version']}
o.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps(result,sort_keys=True))
