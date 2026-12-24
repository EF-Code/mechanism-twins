"""Post-hoc exhaustive 8-bit pixel alphabet diagnostic; no model inference."""
from __future__ import annotations
import argparse,json,pathlib
import numpy as np
from frozen_cnn_floor import DOSES,load_file
from frozen_mnist_floor import load_mnist


def audit(images,indices):
    # Darkening occurs before model-specific preprocessing, as in both audits.
    pixel=np.arange(256,dtype=np.float64)/255
    rows=[]
    for name,mean,scale in [('cnn_source_preprocessing',0.,1.),('mlp_source_preprocessing',.1307,.3081)]:
        x=images[indices].astype(np.float64)/255
        base=((pixel-mean)/scale).astype(np.float16)
        x0=((x-mean)/scale).astype(np.float16)
        for dose in DOSES[1:]:
            changed=base!=((pixel*(1-dose)-mean)/scale).astype(np.float16)
            changed_images=np.any(x0!=((x*(1-dose)-mean)/scale).astype(np.float16),axis=1)
            rows.append({'preprocessing':name,'dose':dose,'changed_pixel_levels':int(changed.sum()),'pixel_levels':np.flatnonzero(changed).tolist(),'held_images':int(len(indices)),'changed_held_images':int(changed_images.sum()),'identical_held_images':int((~changed_images).sum())})
    return {'protocol':'posthoc-input-storage-resolution-v1','storage':'float16','alphabet':'all 256 uint8 pixel values','rows':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=pathlib.Path);p.add_argument('--cnn-results',type=pathlib.Path,default=pathlib.Path('results/frozen_cnn_floor.json'));a=p.parse_args()
    source=json.loads(a.cnn_results.read_text());n=source['per_split'];cohorts=source['cohorts'];ids=np.asarray(source['sample_indices']).reshape(cohorts,2*n)[:,n:].ravel()
    images,_=load_mnist(load_file('t10k-images-idx3-ubyte.gz',a.inputs),load_file('t10k-labels-idx1-ubyte.gz',a.inputs))
    result=audit(images,ids);result['held_sample_indices']=ids.tolist()
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
