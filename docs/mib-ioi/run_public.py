import argparse, hashlib, json, random, runpy, sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--code',type=Path,required=True)
p.add_argument('--model-dir',type=Path,required=True)
p.add_argument('--data',type=Path,required=True)
p.add_argument('--take',type=int,help='Explicit per-split prefix; independent of upstream quick settings')
p.add_argument('--seed',type=int,help='Explicit RNG seed for future runs')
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
    raw=(a.data/(split+'.json')).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected[split]:
        raise ValueError(f'Incorrect dataset revision: {split}')
    rows=json.loads(raw)
    return Dataset.from_list(rows[:a.take])
loader.load_dataset=pinned_data
orig=ioi_utils.get_model_config
def pinned_model(model_name):
    if model_name != 'gpt2': raise ValueError('only pinned GPT-2 authorized')
    return {**orig(model_name),'model_path':str(a.model_dir)}
ioi_utils.get_model_config=pinned_model
entry=a.code/'baselines/ioi_baselines'/(a.entry+'.py')
sys.argv=[str(entry),*a.args]
runpy.run_path(str(entry),run_name='__main__')
