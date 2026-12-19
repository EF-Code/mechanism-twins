import argparse,hashlib,json,os,sys
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--code',type=Path,required=True)
p.add_argument('--model',type=Path,required=True)
p.add_argument('--test',type=Path,required=True)
a = p.parse_args()
assert hashlib.sha256(a.test.read_bytes()).hexdigest() == '030354654ea1b0b0147eb07f427be0f1ac71beed63a784a76d1581f52e722ebc'
sys.path[:0] = [str(a.code),str(a.code/'CausalAbstraction'),str(a.code/'baselines/ioi_baselines')]
import torch
from datasets import Dataset
from transformers import GPT2Config
from tasks.IOI_task.ioi_task import get_causal_model,parse_ioi_example
import tasks.hf_dataloader as loader
from experiments.filter_experiment import FilterExperiment
from neural.pipeline import LMPipeline
from ioi_utils import filter_checker,log_diff
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
data=json.loads(a.test.read_bytes())
loader.load_dataset=lambda dataset, name, *, split, token: Dataset.from_list(data) if (dataset,split)==('mib-bench/ioi','test') else None
records=loader.load_hf_dataset('mib-bench/ioi','test',parse_ioi_example,size=10,ignore_names=['random','abc'])
causal=get_causal_model({'bias':0.,'token_coeff':0.,'position_coeff':0.})
m=LMPipeline(str(a.model),max_new_tokens=1,device='cpu',dtype=torch.float32,max_length=32,logit_labels=True,position_ids=True,config=GPT2Config.from_pretrained(a.model,local_files_only=True))
m.tokenizer.padding_side='left'
with torch.inference_mode():
    kept=FilterExperiment(m,causal,filter_checker).filter(records,batch_size=5)
    result={k:{'eligible':len(kept[k].dataset),'attempted':len(v.dataset)} for k,v in records.items()}
print(json.dumps(result,sort_keys=True))
