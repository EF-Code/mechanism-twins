"""Parity-only test of pyvene's donor bypass using a locally initialized Llama."""
import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path
import torch
from transformers import LlamaConfig,LlamaForCausalLM
import pyvene as pv

ap=argparse.ArgumentParser()
ap.add_argument("ravel",type=Path)
ap.add_argument("--repeats",type=int,default=20)
ap.add_argument("--output",type=Path,required=True)
a=ap.parse_args()
sys.path.insert(0,str(a.ravel.resolve()/"src"))
from methods.distributed_alignment_search import LowRankRotatedSpaceIntervention

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(585)
model=LlamaForCausalLM(LlamaConfig(vocab_size=64,hidden_size=64,
            num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,
            intermediate_size=128,max_position_embeddings=64,pad_token_id=0,
            eos_token_id=63,bos_token_id=1)).eval()
layer=1
config=pv.IntervenableConfig(model_type=type(model),
    representations=[pv.RepresentationConfig(layer,"block_output","pos",1,8)],
    intervention_types=LowRankRotatedSpaceIntervention)
x=pv.IntervenableModel(config,model)
x.disable_model_gradients()
# Inputs are fixed and left padded. Changing their masks, rotary positions,
# donor token indices, order, model checkpoint, dtype or layer invalidates cache.
def input_tuple():
    ids=torch.randint(2,62,(3,18))
    mask=torch.ones_like(ids)
    for row,n in enumerate((1,3,5)):
        ids[row,:n]=0
        mask[row,:n]=0
    pi=model.prepare_inputs_for_generation(input_ids=ids,attention_mask=mask)["position_ids"]
    return dict(input_ids=ids,attention_mask=mask,position_ids=pi)
base=input_tuple(); source=input_tuple()
src_pos=[5,8,11]; base_pos=[9,6,14]; batch=torch.arange(3)
locations={"sources->base":([[ [p] for p in src_pos ]],[[ [p] for p in base_pos ]])}
cached_locations={"sources->base":(None,[[[p] for p in base_pos]])}

# One frozen donor backbone prepass; skip the unnecessary vocabulary head.
def prepare_cache():
    target=[]
    def gather(_, __, output):
        value=output[0] if isinstance(output,tuple) else output
        target.append(value[batch,src_pos].unsqueeze(1).detach())
    h=model.model.layers[layer].register_forward_hook(gather)
    try:
        with torch.no_grad(): model.model(**source,use_cache=False)
    finally:
        h.remove()
    assert len(target)==1 and target[0].shape==(3,1,64)
    return {x.sorted_keys[0]:target[0]}

def forward(cache=None):
    if cache is None:
        return x(base,[source],locations)[1].logits
    return x(base,unit_locations=cached_locations,source_representations=dict(cache))[1].logits

def generate(cache=None):
    b={k:v for k,v in base.items() if k!="position_ids"}
    flags=dict(intervene_on_prompt=True,max_new_tokens=3,do_sample=False,
               pad_token_id=0,output_original_output=False)
    if cache is None:
        return x.generate(b,[source],locations,**flags)[1]
    return x.generate(b,unit_locations=cached_locations,source_representations=dict(cache),**flags)[1]

cache=prepare_cache()
trainable=[p for p in x.parameters() if p.requires_grad]
assert trainable
v=forward()
g0=torch.autograd.grad(v.square().mean(),trainable)
w=forward(cache)
g1=torch.autograd.grad(w.square().mean(),trainable)
assert any(torch.any(g!=0) for g in g0)
delta=float((v-w).abs().max().detach())
grad_delta=max(float((l-r).abs().max()) for l,r in zip(g0,g1))
assert delta <= 1e-7 and grad_delta <= 1e-7,(delta,grad_delta)
with torch.no_grad():
    g=generate(); g_cached=generate(cache)
    assert torch.equal(g,g_cached)
    # A wrong or shuffled donor is not allowed to pass this positive test.
    shuffled={key:t.flip(0) for key,t in cache.items()}
    shuffled_delta=float((forward(shuffled)-w).abs().max())
    assert shuffled_delta>1e-5,shuffled_delta
    def time_fn(fn):
        start=time.perf_counter()
        for _ in range(a.repeats): fn()
        return (time.perf_counter()-start)/a.repeats*1000
    uncached_ms=time_fn(forward);cached_ms=time_fn(lambda:forward(cache))
    prepass_ms=time_fn(prepare_cache)

result=dict(scope="random local FP32 Llama, one native pyvene block, frozen donor",
    torch=torch.__version__,pyvene=importlib.metadata.version("pyvene"),
    transformers=importlib.metadata.version("transformers"),repeats=a.repeats,
    max_logit_error=delta,max_trainable_gradient_error=grad_delta,
    greedy_ids_equal=True,wrong_donor_max_logit_delta=shuffled_delta,
    uncached_forward_ms=uncached_ms,cached_forward_ms=cached_ms,cache_prepass_ms=prepass_ms,
    cached_shape=list(next(iter(cache.values())).shape))
a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps(result,sort_keys=True))
