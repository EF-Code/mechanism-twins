"""Independent frozen CNN precision-floor replication using ordinary MNIST images.

No optimization, weight changes, patching, remote code execution, or targeted inputs.
"""
from __future__ import annotations
import argparse, hashlib, json, math, pathlib, urllib.request
import numpy as np
from frozen_mnist_floor import FILES as MLP_FILES, REGIMES, TOLERANCE, load_mnist, margin, classify
from frozen_mnist_uncertainty import rank_threshold

REVISION='1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5'
MODEL_FILE='mnist-12.onnx'
MODEL_SHA='5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd'
FILES={
 MODEL_FILE:(f'https://huggingface.co/onnxmodelzoo/mnist-12/resolve/{REVISION}/{MODEL_FILE}',MODEL_SHA),
 't10k-images-idx3-ubyte.gz':MLP_FILES['images'],
 't10k-labels-idx1-ubyte.gz':MLP_FILES['labels'],
}
DOSES=(0.,.00001,.0001,.001,.01,.1)
N=128;COHORTS=4;SEED=95127;ALPHA=.05;CHUNK=32
REGIME_NAMES={f'{s}/{c}':(s,c) for s,c in REGIMES}

# Validate exact graph topology, operation parameters and pinned tensor schema.
OPS=('Conv','Add','Relu','MaxPool','Conv','Add','Relu','MaxPool','Reshape','Reshape','MatMul','Add')
SHAPES={'Parameter5':(8,1,5,5),'Parameter6':(8,1,1),'Parameter87':(16,8,5,5),'Parameter88':(16,1,1),'Parameter193':(16,4,4,10),'Parameter194':(1,10)}


def load_file(name,directory):
 url,digest=FILES[name]
 if directory is None:
  with urllib.request.urlopen(url,timeout=60) as f:blob=f.read()
 else:blob=(directory/name).read_bytes()
 if hashlib.sha256(blob).hexdigest()!=digest:raise ValueError(f'{name} SHA-256 mismatch')
 return blob


def load_cnn(blob):
 import onnx
 from onnx import helper,numpy_helper
 if hashlib.sha256(blob).hexdigest()!=MODEL_SHA:raise ValueError('unrecognized model bytes')
 m=onnx.load_model_from_string(blob);onnx.checker.check_model(m)
 if [(o.domain,o.version) for o in m.opset_import]!=[('',12)] or m.functions:raise ValueError('unexpected opset/functions')
 nodes=m.graph.node
 if tuple(n.op_type for n in nodes)!=OPS or any(n.domain for n in nodes):raise ValueError('unexpected graph operators')
 # Bind all intermediate edges to the expected architecture, not merely op names.
 expected=[('Input3','Parameter5'),(nodes[0].output[0],'Parameter6'),(nodes[1].output[0],),(nodes[2].output[0],),(nodes[3].output[0],'Parameter87'),(nodes[4].output[0],'Parameter88'),(nodes[5].output[0],),(nodes[6].output[0],),(nodes[7].output[0],'Pooling160_Output_0_reshape0_shape'),('Parameter193','Parameter193_reshape1_shape'),(nodes[8].output[0],nodes[9].output[0]),(nodes[10].output[0],'Parameter194')]
 if [tuple(n.input) for n in nodes]!=expected or m.graph.output[0].name!=nodes[-1].output[0]:raise ValueError('unexpected graph edges')
 attrs=[{a.name:helper.get_attribute_value(a) for a in n.attribute} for n in nodes]
 conv={'kernel_shape':[5,5],'strides':[1,1],'auto_pad':b'SAME_UPPER','group':1,'dilations':[1,1]}
 pool=lambda k:{'kernel_shape':[k,k],'strides':[k,k],'pads':[0,0,0,0],'auto_pad':b'NOTSET'}
 if attrs!=[conv,{}, {},pool(2),conv,{}, {},pool(3),{},{},{},{}]:raise ValueError('unexpected graph attributes')
 arr={t.name:numpy_helper.to_array(t) for t in m.graph.initializer}
 if set(arr)!=set(SHAPES)|{'Pooling160_Output_0_reshape0_shape','Parameter193_reshape1_shape'}:raise ValueError('unexpected tensor set')
 for name,shape in SHAPES.items():
  if arr[name].shape!=shape or arr[name].dtype!=np.float32 or not np.isfinite(arr[name]).all():raise ValueError(f'invalid tensor: {name}')
 if arr['Pooling160_Output_0_reshape0_shape'].tolist()!=[1,256] or arr['Parameter193_reshape1_shape'].tolist()!=[256,10]:raise ValueError('unexpected reshape')
 return {n:arr[n] for n in SHAPES}


def conv(x,w):
 # ONNX SAME_UPPER, odd 5x5 kernel, stride/dilation one: symmetrical zero pad.
 n,c,h,b=x.shape;o,ic,k1,k2=w.shape
 if ic!=c or (k1,k2)!=(5,5):raise ValueError('unexpected kernel')
 p=np.pad(x,((0,0),(0,0),(2,2),(2,2)))
 windows=np.lib.stride_tricks.sliding_window_view(p,(5,5),axis=(2,3)).transpose(0,2,3,1,4,5)
 result=windows.reshape(n*h*b,c*25) @ w.reshape(o,c*25).T
 return result.reshape(n,h,b,o).transpose(0,3,1,2)


def pool(x,k):
 n,c,h,w=x.shape;h2,w2=h//k,w//k
 return x[:,:,:h2*k,:w2*k].reshape(n,c,h2,k,w2,k).max(axis=(3,5))


def forward(raw,weights,storage,compute,dose=0.,chunk=CHUNK):
 cast=lambda v:v.astype(storage).astype(compute)
 w={n:cast(a) for n,a in weights.items()}
 outs=[];hidden1=[];hidden2=[]
 for start in range(0,len(raw),chunk):
  x=raw[start:start+chunk].reshape(-1,1,28,28).astype(np.float64)/255.*(1.-dose)
  a=pool(np.maximum(conv(cast(x),w['Parameter5'])+w['Parameter6'],0),2)
  b=pool(np.maximum(conv(cast(a),w['Parameter87'])+w['Parameter88'],0),3)
  z=cast(b.reshape(len(x),256)) @ w['Parameter193'].reshape(256,10)+w['Parameter194']
  outs.append(z.astype(np.float64));hidden1.append(a.astype(np.float64));hidden2.append(b.astype(np.float64))
 result=tuple(np.concatenate(v,axis=0) for v in (outs,hidden1,hidden2))
 if not all(np.isfinite(a).all() for a in result):raise ValueError('nonfinite outputs')
 return result


def rms(a,b):
 delta=(a-b).reshape(len(a),-1);return np.sqrt(np.mean(delta**2,axis=1))


def describe(v):return {'mean':float(np.mean(v)), 'median':float(np.median(v)), 'maximum':float(np.max(v))}


def split(prior,uncertainty):
 excluded=set(prior['calibration_indices']+prior['held_indices']+uncertainty['sample_indices'])
 if len(excluded)!=2560:raise ValueError('unexpected number of prior images')
 candidates=np.setdiff1d(np.arange(10000),np.array(sorted(excluded)))
 ids=np.random.default_rng(SEED).permutation(candidates)[:2*N*COHORTS]
 assert len(set(ids))==len(ids) and not set(ids)&excluded
 return ids,sorted(excluded)


def ort_check(blob,weights,x,y):
 import onnxruntime as ort
 options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
 options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
 session=ort.InferenceSession(blob,sess_options=options,providers=['CPUExecutionProvider'])
 if session.get_providers()!=['CPUExecutionProvider']:raise ValueError('unexpected ORT provider')
 arr=np.concatenate([session.run(None,{'Input3':((image.reshape(1,1,28,28).astype(np.float64)/255.).astype(np.float32))})[0] for image in x]).astype(np.float64)
 np_logits=forward(x,weights,'float32','float32')[0]
 dif=np.abs(arr-np_logits);correct=int((arr.argmax(1)==y).sum());agree=int((arr.argmax(1)==np_logits.argmax(1)).sum())
 if dif.max()>1e-3 or agree!=len(x) or correct/len(x)<.95:raise ValueError(f'ORT parity failed: max {dif.max()}, agreement {agree}, accuracy {correct}/{len(x)}')
 return {'n':len(x),'provider':'CPUExecutionProvider','graph_optimizations':'disabled','accuracy_correct':correct,'argmax_agreement':agree,'logit_max_abs_difference':float(dif.max()),'logit_mean_abs_difference':float(dif.mean()),'onnxruntime':ort.__version__}


def audit(blob,weights,images,labels,ids,excluded):
 import onnx
 xall=images[ids];yall=labels[ids];framework=ort_check(blob,weights,xall,yall)
 rows=[];repeat_rows=[]
 for cohort,chunk in enumerate(ids.reshape(COHORTS,2*N)):
  x,y=images[chunk],labels[chunk]
  refs={dose:forward(x,weights,'float64','float64',dose) for dose in DOSES}
  ref_m={d:margin(v[0],y) for d,v in refs.items()}
  for storage,compute in REGIMES:
   measured={dose:forward(x,weights,storage,compute,dose) for dose in DOSES}
   repeat=forward(x,weights,storage,compute)
   single=np.concatenate([forward(x[j:j+1],weights,storage,compute)[0] for j in range(16)])
   repeat_rows.append({'cohort':cohort,'storage':storage,'compute':compute,'same_shape_repeat_logit_max':float(np.max(np.abs(repeat[0]-measured[0.][0]))),'singleton_vs_chunk_logit_max':float(np.max(np.abs(single-measured[0.][0][:16]))),'argmax_agreement_unchanged':int((measured[0.][0].argmax(1)==refs[0.][0].argmax(1)).sum())})
   measured_m={d:margin(v[0],y) for d,v in measured.items()}
   shams={d:np.abs(measured_m[d]-ref_m[d]) for d in DOSES}
   unchanged=shams[0.][:N]
   unm_rank=rank_threshold(unchanged,ALPHA);unm_max=max(TOLERANCE,float(unchanged.max()))
   for d in DOSES:
    cal,held=np.split(shams[d],2)
    thresholds={'fixed':TOLERANCE,'unchanged_rank':unm_rank,'matched_rank':rank_threshold(cal,ALPHA),'unchanged_max':unm_max,'matched_max':max(TOLERANCE,float(cal.max()))}
    truth=(ref_m[d]-ref_m[0.])[N:];cross=(measured_m[d]-ref_m[0.])[N:];paired=(measured_m[d]-measured_m[0.])[N:]
    row={'cohort':cohort,'storage':storage,'compute':compute,'darkening_fraction':d,'n':N,'held_sham_abs':describe(held),'thresholds':{k:{'value':q,'sham_exceedances':int((held>q).sum())} for k,q in thresholds.items()},'reference_effect_abs':describe(np.abs(truth)), 'cross_contrast_error_abs':describe(np.abs(cross-truth)),'paired_contrast_error_abs':describe(np.abs(paired-truth)),'layer1_sham_rms':describe(rms(measured[d][1][N:],refs[d][1][N:])),'layer2_sham_rms':describe(rms(measured[d][2][N:],refs[d][2][N:])),'layer1_reference_change_rms':describe(rms(refs[d][1][N:],refs[0.][1][N:])),'layer2_reference_change_rms':describe(rms(refs[d][2][N:],refs[0.][2][N:]))}
    if d:
     row['positive_controls']={name:{'cross':classify(cross,truth,q),'paired':classify(paired,truth,q)} for name,q in [('unchanged_rank',unm_rank),('unchanged_max',unm_max)]}
    rows.append(row)
 return {'protocol':'frozen-onnx-cnn-floor-v1','seed':SEED,'per_split':N,'cohorts':COHORTS,'alpha':ALPHA,'chunk':CHUNK,'checkpoint_revision':REVISION,'checkpoint_parameters':sum(a.size for a in weights.values()),'file_sha256':{k:v[1] for k,v in FILES.items()},'numpy':np.__version__,'onnx':onnx.__version__,'prior_excluded_indices':excluded,'sample_indices':ids.tolist(),'framework_parity':framework,'rows':rows,'repeat_shape_checks':repeat_rows}


def self_test():
 # Hand-solvable center-pixel kernel, zero padding, valid pooling; no CNN inference required.
 a=np.arange(25.,dtype=np.float64).reshape(1,1,5,5);w=np.zeros((1,1,5,5));w[0,0,2,2]=1
 np.testing.assert_array_equal(conv(a,w),a)
 w[:]=1;assert conv(a,w)[0,0,2,2]==300.;assert conv(a,w)[0,0,0,0]==54.
 np.testing.assert_array_equal(pool(a,2),np.array([[[[6.,8.],[16.,18.]]]]))
 np.testing.assert_array_equal(pool(a,3),np.array([[[[12.]]]]))
 np.testing.assert_array_equal(rms(a,a),[0.])
 assert rank_threshold(np.arange(1.,129.),.05)==123.


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=pathlib.Path);p.add_argument('--self-test',action='store_true');p.add_argument('--verify-repeat',action='store_true');p.add_argument('--prior',type=pathlib.Path,default=pathlib.Path('results/frozen_mnist_floor.json'));p.add_argument('--uncertainty',type=pathlib.Path,default=pathlib.Path('results/frozen_mnist_uncertainty.json'));args=p.parse_args();self_test()
 if args.self_test:print('convolution, pooling and rank controls passed');return
 prior=json.loads(args.prior.read_text());uncertainty=json.loads(args.uncertainty.read_text());ids,excluded=split(prior,uncertainty)
 blob=load_file(MODEL_FILE,args.inputs);weights=load_cnn(blob);images,labels=load_mnist(load_file('t10k-images-idx3-ubyte.gz',args.inputs),load_file('t10k-labels-idx1-ubyte.gz',args.inputs))
 result=audit(blob,weights,images,labels,ids,excluded)
 if args.verify_repeat:
  other=audit(blob,weights,images,labels,ids,excluded)
  if result!=other:raise ValueError('full evaluation did not repeat exactly')
 print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
