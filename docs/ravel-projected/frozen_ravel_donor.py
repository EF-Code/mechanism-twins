from collections import OrderedDict
import time

def source_key(source, loc):
    return (tuple(map(tuple,loc)),tuple((k,str(v.dtype),tuple(v.shape),v.detach().cpu().contiguous().numpy().tobytes()) for k,v in sorted(source.items())))

class FrozenCache:
    def __init__(self, wrapper, layer, torch):
        self.x,self.model,self.layer,self.t=wrapper,wrapper.model,layer,torch
        self.block=self.model.model.layers[layer]
        self.entries=OrderedDict()
        self.signature=self.scope()
        self.event=None

    def scope(self):
        m,b,x=self.model,self.block,self.x
        if m.training or b.training or b is not m.model.layers[self.layer] or x.model is not m or len(x.sorted_keys)!=1 or any(p.requires_grad for p in m.parameters()):
            raise ValueError("Requires one pinned site in a frozen eval model")
        desc=lambda v:(id(v),v.data_ptr(),str(v.dtype),str(v.device),v._version)
        return (id(m),id(b),self.layer,tuple(x.sorted_keys),tuple(map(desc,m.parameters())),tuple(map(desc,m.buffers())))

    def capture(self, source, sl):
        t=self.t
        got=[]
        def capture(_,__,out):
            h=out[0] if isinstance(out,tuple) else out
            pos=t.tensor(sl,device=h.device)
            got.append(h[t.arange(len(pos),device=h.device)[:,None],pos].detach().clone())
        handle=self.block.register_forward_hook(capture)
        try:
            with t.no_grad():
                self.model.model(**source,use_cache=False)
        finally:
            handle.remove()
        if len(got)!=1: raise ValueError("Expected one frozen activation")
        return got[0]

    def runtime_scope(self):
        t=self.t
        if t.is_autocast_enabled('cpu') or t.is_autocast_enabled('cuda'):
            raise ValueError("Autocast invalidates donor scope")
        return self.scope()

    def get(self, source, sl):
        start=time.perf_counter()
        if self.runtime_scope()!=self.signature:
            self.entries.clear()
            raise ValueError("Model identity/device/precision changed")
        key=source_key(source,sl)
        hit=key in self.entries
        if not hit:
            self.entries[key]=self.capture(source,sl)
            if len(self.entries)>8:
                self.entries.popitem(last=False)
        else:
            self.entries.move_to_end(key)
        self.event=dict(hit=hit,seconds=time.perf_counter()-start)
        return self.entries[key]

    def step(self,batch,locations,pad):
        t=self.t
        source={k:batch['source_'+k] for k in ('input_ids','attention_mask')}
        add=lambda d:d.update(position_ids=self.model.prepare_inputs_for_generation(**d)['position_ids'])
        add(source)
        ids=t.cat((batch['input_ids'],batch['labels'].masked_fill(batch['labels']<0,pad)),dim=-1)
        base={'input_ids':ids,'attention_mask':(ids!=pad).to(batch['attention_mask'].dtype)}
        add(base)
        sl=[locations[k]['inv_position'] for k in batch['source_split']]
        bl=[locations[k]['inv_position'] for k in batch['split']]
        # PyVene consumes the dictionary, so always pass a fresh mapping.
        rep=self.get(source,sl)
        native={'sources->base':([sl],[bl])}
        cached={'sources->base':(None,[bl])}
        if rep is None:
            return self.x(base,[source],native)[1]
        return self.x(base,unit_locations=cached,source_representations={self.x.sorted_keys[0]:rep})[1]

class RunnerRowCache(FrozenCache):
    def __init__(self, wrapper, layer, torch, capacity, checkpoint):
        from row_donor_lru import FrozenDonorRowLRU
        from importlib.metadata import version
        super().__init__(wrapper,layer,torch)
        self.contract=(checkpoint,torch.__version__,version('pyvene'),
                       version('transformers'),str(wrapper.model.config._attn_implementation))
        self.rows=FrozenDonorRowLRU(torch,signature=self.row_scope(),batch_size=4,prompt_width=48,
            hidden_size=2048,dtype=torch.bfloat16,capacity=capacity)

    def row_scope(self):
        if self.t.get_num_threads()!=1 or self.t.get_num_interop_threads()!=1:
            raise ValueError("Row-cache CPU thread scope changed")
        return self.contract,self.runtime_scope()

    def get(self, source, sl):
        start=time.perf_counter()
        try:
            if any(len(x)!=1 for x in sl):
                raise ValueError('Row caching requires one donor position per row')
            hooks=[x[0] for x in sl]
            rep,self.event=self.rows.acquire(source,hooks,signature=self.row_scope(),
                capture=lambda src,physical:self.capture(src,[[h] for h in physical]))
        except ValueError:
            self.rows.entries.clear()
            raise
        self.event['seconds']=time.perf_counter()-start
        return rep

def test_key(t):
    data={'input_ids':t.tensor([[1,2],[3,4]]),'attention_mask':t.ones(2,2,dtype=t.long),'position_ids':t.tensor([[0,1],[0,1]])}
    orig=source_key(data,[[0],[1]])
    assert orig==source_key({k:v.clone() for k,v in data.items()},[[0],[1]])
    assert orig!=source_key({k:v.flip(0) for k,v in data.items()},[[1],[0]])
    assert orig!=source_key(data,[[1],[1]])
    for k in data:
        other={x:v.clone() for x,v in data.items()}
        other[k][0,0]+=1
        assert orig!=source_key(other,[[0],[1]])
    print("Exact ordered cache-key cases pass")
