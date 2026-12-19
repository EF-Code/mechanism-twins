"""Native PyVene toy integration, including reordered donors and stale-binding rejection."""
import sys
from pathlib import Path
import torch
import pyvene as pv
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0,str(Path(sys.argv[1])/'src'))
from methods.distributed_alignment_search import LowRankRotatedSpaceIntervention
from utils.intervention_utils import get_intervention_config, train_intervention_step
from frozen_ravel_donor import FrozenCache, test_key

torch.set_num_threads(1)
torch.manual_seed(585)
test_key(torch)
m=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
    num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2)).eval()
x=pv.IntervenableModel(get_intervention_config(type(m),'block_output',0,
    LowRankRotatedSpaceIntervention,intervention_dimension=4),m)
x.set_device(m.device)
x.disable_model_gradients()
cache=FrozenCache(x,0,torch)
p=[z for z in x.parameters() if z.requires_grad]
batch=dict(input_ids=torch.tensor([[0,3,4,5],[0,6,7,8]]),
    attention_mask=torch.tensor([[0,1,1,1],[0,1,1,1]]),
    source_input_ids=torch.tensor([[0,9,10,11],[0,12,13,14]]),
    source_attention_mask=torch.tensor([[0,1,1,1],[0,1,1,1]]),
    labels=torch.tensor([[15,16],[17,18]]),split=['a','b'],source_split=['b','a'])
sites={'a':{'inv_position':[2]},'b':{'inv_position':[3]}}
shuffled={k:(v.flip(0) if torch.is_tensor(v) else v[::-1]) for k,v in batch.items()}
for data,hit in [(batch,False),(batch,True),(shuffled,False),(shuffled,True)]:
    y=train_intervention_step(x,data,sites,0).logits
    z=cache.step(data,sites,0).logits
    torch.testing.assert_close(y,z,rtol=0,atol=0)
    a=torch.autograd.grad(y.float().square().sum(),p)
    b=torch.autograd.grad(z.float().square().sum(),p)
    for ga,gb in zip(a,b,strict=True):torch.testing.assert_close(ga,gb,rtol=0,atol=0)
    assert cache.event['hit']==hit
for i in range(1,10):
    other={**batch,'source_input_ids':batch['source_input_ids'].clone()}
    other['source_input_ids'][0,-1]=17+i
    cache.step(other,sites,0)
    assert cache.event['hit'] is False and len(cache.entries)<=8
assert len(cache.entries)==8
cache.step(batch,sites,0)
assert cache.event['hit'] is False and len(cache.entries)==8, 'Old donor should have evicted'
with torch.no_grad():
    next(m.parameters()).add_(0)
try:
    cache.step(batch,sites,0)
except ValueError as exc:
    assert 'changed' in str(exc)
else:
    raise AssertionError('Stale model cache was accepted')
print('Native PyVene toy logits/gradients exact on all four cases; reorder misses; eight-entry eviction and stale-model rejection verified')
