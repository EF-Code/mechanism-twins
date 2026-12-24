"""Graph-cut observability on a public frozen ViT, using actual ORT CPU tensors.

Ordinary MNIST images and global brightness; no training, target search or capability edits.
"""
from __future__ import annotations
import argparse,copy,hashlib,itertools,json,math,pathlib,urllib.request
from collections import Counter
import numpy as np
import onnx
from onnx import AttributeProto,TensorProto,helper,numpy_helper
from onnx.reference import ReferenceEvaluator
import onnxruntime as ort
from frozen_cnn_floor import load_file
from frozen_mnist_floor import load_mnist,margin
from precision_observability import equals_per_sample,qrank
from observability import fit_paired_bound,decision_masks

REVISION='705c21ce9a7e249286996d4a0cd0caffd1d18e45'
SHA='2247fc1821ab2936191dd5a6b1f9ca86015e386fc8fc7ad59cdf60fab4a8aa12'
URL=f'https://huggingface.co/seninandrew/vit-mnist/resolve/{REVISION}/model.onnx'
INPUT='pixel_values';OUTPUT='logits';LN_PARTIAL='/m/vit/layers.0/layernorm_before/LayerNormalization_output_0'
CUTS=(INPUT,'/m/vit/embeddings/Add_output_0',*(f'/m/vit/layers.{i}/Add_1_output_0' for i in range(4)))
CUT_NAMES=('input','embedding_residual','block0_residual','block1_residual','block2_residual','block3_residual')
SHAPES=(('batch',1,28,28),)+(('batch',17,64),)*5
N=128;COHORTS=4;SEED=71831;ALPHA=.05;REF_BATCH=32
DOSES=(('identical',0.),('dark_0.001pct',.00001),('bright_0.001pct',-.00001),('dark_0.01pct',.0001),('dark_0.1pct',.001),('dark_1pct',.01))
REGIMES=tuple(itertools.product(('float16','float32'),repeat=3))
OPS={'Constant','Unsqueeze','Add','MatMul','Shape','Concat','Gather','Reshape','Transpose','Mul','LayerNormalization','Softmax','Div','Erf','Conv','Slice','ConstantOfShape','Equal','Where','Expand','Gemm'}


def load_model(directory):
    if directory is None:
        with urllib.request.urlopen(URL,timeout=60) as f:blob=f.read()
    else:blob=(directory/'vit-mnist.onnx').read_bytes()
    if hashlib.sha256(blob).hexdigest()!=SHA:raise ValueError('public model bytes did not match pinned SHA')
    m=onnx.load_model_from_string(blob);onnx.checker.check_model(m)
    if [(o.domain,o.version) for o in m.opset_import]!=[('',17)] or m.functions or len(m.graph.node)!=393:raise ValueError('unexpected graph')
    if set(n.op_type for n in m.graph.node)!=OPS or any(n.domain for n in m.graph.node):raise ValueError('unexpected operator set')
    if [v.name for v in m.graph.input]!=[INPUT] or [v.name for v in m.graph.output]!=[OUTPUT]:raise ValueError('unexpected graph I/O')
    if len(m.graph.initializer)!=72 or any(t.data_type!=TensorProto.FLOAT or t.data_location==TensorProto.EXTERNAL for t in m.graph.initializer):raise ValueError('unexpected initializer schema')
    if sum(numpy_helper.to_array(t).size for t in m.graph.initializer)!=139018:raise ValueError('unexpected parameter count')
    return blob,m


def full_cut(graph,cut):
    # DAG reachability, including shape edges. Removal of one tensor from taint
    # propagation must disconnect *every* path from image input to logits.
    values={v.name for v in graph.input}|{out for n in graph.node for out in n.output}
    if cut not in values or [v.name for v in graph.input]!=[INPUT]:raise ValueError('missing cut / additional graph input')
    tainted={INPUT}-{cut}
    for n in graph.node:
        if set(n.input)&tainted:tainted.update(set(n.output)-{cut})
    return OUTPUT not in tainted


def cast_node(source,dest,dtype,name):return helper.make_node('Cast',[source],[dest],to=dtype,name=name)


def instrument(original,regime):
    # Copy; never mutate the pinned source. All consumers of the declared tensor
    # receive the cast-back storage tensor; it is also the observed output.
    inp,weights,residual=regime;m=copy.deepcopy(original);g=m.graph
    before=[];replace={};outnames=[];nodes=[];new_initializers=[]
    for t in g.initializer:
        if weights=='float16':
            h=t.name+'__mt_weight_half';a=numpy_helper.to_array(t).astype(np.float16)
            if not np.isfinite(a).all():raise ValueError('weight storage overflow')
            new_initializers.append(numpy_helper.from_array(a,h));before.append(cast_node(h,t.name,TensorProto.FLOAT,t.name+'__mt_weight_cast'))
        else:new_initializers.append(copy.deepcopy(t))
    del g.initializer[:];g.initializer.extend(new_initializers)
    def boundary(name,half):
        if half:
            h=name+'__mt_half';c=name+'__mt_consumed'
            return c,[cast_node(name,h,TensorProto.FLOAT16,h+'_cast'),cast_node(h,c,TensorProto.FLOAT,c+'_cast')]
        return name,[]
    c,prefix=boundary(INPUT,inp=='float16')
    if inp=='float32':
        c=INPUT+'__mt_identity';prefix=[helper.make_node('Identity',[INPUT],[c],name=c)]
    replace[INPUT]=c;outnames.append(c);nodes.extend(before+prefix)
    for old in g.node:
        n=copy.deepcopy(old)
        for j,src in enumerate(n.input):n.input[j]=replace.get(src,src)
        nodes.append(n)
        for name in n.output:
            if name in CUTS[1:]:
                c,suffix=boundary(name,residual=='float16');replace[name]=c;outnames.append(c);nodes.extend(suffix)
    del g.node[:];g.node.extend(nodes)
    if len(outnames)!=len(CUTS):raise ValueError('not all cuts observed')
    for name,shape in zip(outnames,SHAPES):
        # Must be an actual input of a downstream consumer, not an observational copy.
        if not any(name in n.input for n in g.node) or not full_cut(g,name):raise ValueError('instrumented tensor is not a complete consumed graph cut')
        g.output.append(helper.make_tensor_value_info(name,TensorProto.FLOAT,list(shape)))
    onnx.checker.check_model(m)
    return m,tuple(outnames)


def reference_model(original):
    m=copy.deepcopy(original)
    for t in m.graph.initializer:
        if t.data_type==TensorProto.FLOAT:t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float64),t.name))
    for n in m.graph.node:
        for a in n.attribute:
            if a.type==AttributeProto.TENSOR and a.t.data_type==TensorProto.FLOAT:a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float64),a.t.name))
    for vi in list(m.graph.input)+list(m.graph.output)+list(m.graph.value_info):
        if vi.type.tensor_type.elem_type==TensorProto.FLOAT:vi.type.tensor_type.elem_type=TensorProto.DOUBLE
    onnx.checker.check_model(m);return m


def session(blob):
    s=ort.SessionOptions();s.intra_op_num_threads=1;s.inter_op_num_threads=1;s.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL;s.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    run=ort.InferenceSession(blob,sess_options=s,providers=['CPUExecutionProvider'])
    if run.get_providers()!=['CPUExecutionProvider']:raise ValueError('unexpected provider')
    return run


def normalize(raw,dose):return (np.clip(raw.reshape(-1,1,28,28).astype(np.float64)/255.*(1-dose),0,1)-.1307)/.3081


def runtime_forward(run,x):
    # Singleton so whole-batch and per-observation equality coincide.
    pieces=[]
    for image in x:
        feed=image[np.newaxis].astype(np.float32)
        result=run.run(None,{INPUT:feed})
        if len(result)>1:
            name=run.get_outputs()[1].name
            expected=feed.astype(np.float16).astype(np.float32) if name==INPUT+'__mt_consumed' else feed
            if not np.array_equal(result[1].view(np.uint32),expected.view(np.uint32)):raise ValueError('observed consumed input does not match feed')
        if not all(np.isfinite(a).all() for a in result):raise ValueError('nonfinite runtime tensor')
        pieces.append([a.copy() for a in result])
    return tuple(np.concatenate(p,axis=0) for p in zip(*pieces))


def reference_forward(ref,x):
    results=[]
    for start in range(0,len(x),REF_BATCH):
        a=ref.run(None,{INPUT:x[start:start+REF_BATCH]})[0]
        if a.dtype!=np.float64 or not np.isfinite(a).all():raise ValueError('reference output not finite double')
        results.append(a)
    return np.concatenate(results)


def split(directory):
    first=json.loads((directory/'frozen_mnist_floor.json').read_text());unc=json.loads((directory/'frozen_mnist_uncertainty.json').read_text());cnn=json.loads((directory/'frozen_cnn_floor.json').read_text())
    import gzip
    with gzip.open(directory/'precision_observability.json.gz','rt') as f:obs=json.load(f)
    previous=set(first['calibration_indices']+first['held_indices']+unc['sample_indices']+cnn['sample_indices']+obs['sample_indices'])
    if len(previous)!=4608:raise ValueError('unexpected prior exclusions')
    remain=np.setdiff1d(np.arange(10000),sorted(previous));ids=np.random.default_rng(SEED).permutation(remain)[:2*N*COHORTS]
    assert len(set(ids))==len(ids) and not set(ids)&previous
    return ids,sorted(previous)


def earliest_full_cut(before,after):
    first=np.full(len(before[0]),-1,dtype=np.int8);last=None
    for i,(b,a) in enumerate(zip(before[1:],after[1:])):
        same=equals_per_sample(b,a)
        if last is not None and np.any(last&~same):raise ValueError('complete cut equal but downstream cut unequal; suffix invariant failed')
        first[(first<0)&same]=i;last=same
    output_equal=equals_per_sample(before[0],after[0]);erased=first>=0
    if np.any(erased&~output_equal):raise ValueError('complete cut equal but output unequal; suffix invariant failed')
    return first,output_equal


def assess(delta,truth,residual,survivor,q):
    masks=decision_masks(delta,survivor,q);call=masks['resolved_positive']|masks['resolved_negative'];correct=call&(np.abs(truth)>1e-12)&(np.sign(truth)==np.sign(delta))
    return {'threshold':q if math.isfinite(q) else None,'survivors':int(survivor.sum()),'interval_misses':int((survivor&(residual>q)).sum()),'resolved':int(call.sum()),'correct_sign':int(correct.sum()),'wrong_or_reference_zero':int((call&~correct).sum()),'indeterminate':int(masks['indeterminate'].sum())}


def audit(blob,m,images,labels,ids,excluded):
    if not all(full_cut(m.graph,c) for c in CUTS) or full_cut(m.graph,LN_PARTIAL):raise ValueError('original graph cut checks failed')
    runs={};source_cut_records=[]
    for r in REGIMES:
        g,observed=instrument(m,r);runs[r]=session(g.SerializeToString());source_cut_records.append({'regime':list(r),'consumed_names':list(observed),'all_complete_cuts':True})
    original=session(blob);ref=ReferenceEvaluator(reference_model(m));xall=normalize(images[ids],0.);yall=labels[ids]
    native=runtime_forward(original,xall)[0];uncast=runtime_forward(runs[('float32','float32','float32')],xall)[0]
    if not np.array_equal(native.view(np.uint32),uncast.view(np.uint32)):raise ValueError('uncast instrumentation perturbed original actual logits')
    refbase=reference_forward(ref,xall);err=np.abs(refbase-native);correct=int((native.argmax(1)==yall).sum());agreement=int((native.argmax(1)==refbase.argmax(1)).sum())
    if err.max()>.001 or agreement!=len(ids) or correct/len(ids)<.95:raise ValueError(f'F64 reference parity failed {err.max()}, {agreement}, {correct}')
    rs=np.concatenate([ref.run(None,{INPUT:xall[j:j+1]})[0] for j in range(16)]);rb=refbase[:16];ref_shape_difference=float(np.max(np.abs(rs-rb)))
    rows=[];invariant_checks=0
    for cohort,index in enumerate(ids.reshape(COHORTS,2*N)):
        raw,y=images[index],labels[index];x={n:normalize(raw,d) for n,d in DOSES}
        truths={n:margin(reference_forward(ref,z),y) for n,z in x.items()}
        for r,run in runs.items():
            base=runtime_forward(run,x['identical']);m0=margin(base[0].astype(np.float64),y)
            q_single=qrank(np.abs(m0[:N]-truths['identical'][:N]))
            for condition,d in DOSES:
                changed=runtime_forward(run,x[condition]);first,equal_out=earliest_full_cut(base,changed);survivor=first<0;erased=~survivor
                if condition=='identical' and not np.all(first==0):raise ValueError('identical-input sham did not erase at input')
                invariant_checks+=int(erased.sum())
                truth=truths[condition]-truths['identical'];delta=margin(changed[0].astype(np.float64),y)-m0;residual=np.abs(delta-truth)
                cls_equal=equals_per_sample(base[2][:,0,:],changed[2][:,0,:]);full_emb_equal=equals_per_sample(base[2],changed[2]);false_cls=cls_equal&~full_emb_equal&~equal_out
                q_all=qrank(residual[:N]);q_matched=fit_paired_bound(delta[:N],truth[:N],survivor[:N],alpha=ALPHA).radius
                held=survivor[N:];e=erased[N:];tr=truth[N:];de=delta[N:];err_held=residual[N:]
                row={'cohort':cohort,'input_storage':r[0],'weight_storage':r[1],'residual_storage':r[2],'condition':condition,'darkening_fraction':d,'n':N,'cal_survivors':int(survivor[:N].sum()),'held_earliest_erasure':{k:int((first[N:]==j).sum()) for j,k in enumerate(CUT_NAMES)},'held_erased_reference_nonzero':int((e&(np.abs(tr)>1e-12)).sum()),'held_output_equal_without_full_cut_erasure':int((equal_out[N:]&held).sum()),'held_cls_equal':int(cls_equal[N:].sum()),'held_false_cls_erasure':int(false_cls[N:].sum()),'held_false_cls_erasure_reference_nonzero':int((false_cls[N:]&(np.abs(tr)>1e-12)).sum()),'held_reference_mean_abs':float(np.mean(np.abs(tr))),'held_paired_mae':float(err_held.mean()),'methods':{k:assess(de,tr,err_held,held,q) for k,q in [('transferred_single_rank',q_single),('matched_paired_all_rank',q_all),('matched_paired_survivor_rank',q_matched)]}}
                rows.append(row)
    return {'protocol':'frozen-vit-complete-cut-observability-v1','revision':REVISION,'sha256':SHA,'parameters':139018,'numpy':np.__version__,'onnx':onnx.__version__,'onnxruntime':ort.__version__,'provider':'CPUExecutionProvider','optimization':'disabled','runtime_batch_size':1,'reference_batch_size':REF_BATCH,'seed':SEED,'per_split':N,'cohorts':COHORTS,'prior_excluded_indices':excluded,'sample_indices':ids.tolist(),'original_graph_cuts':list(CUTS),'layernorm_before_is_cut':False,'actual_consumer_cut_checks':source_cut_records,'parity':{'n':len(ids),'uncast_instrumentation_bitwise_logit_match':True,'reference_argmax_agreement':agreement,'original_accuracy_correct':correct,'reference_logit_max_abs_difference':float(err.max()),'reference_logit_mean_abs_difference':float(err.mean()),'reference_singleton_vs_batch_max_abs_difference':ref_shape_difference},'exact_suffix_invariance_checks':invariant_checks,'rows':rows}


def self_test():
    # Residual bypass makes a normalization output an incomplete cut; full join is complete.
    g=helper.make_graph([helper.make_node('Identity',[INPUT],['branch']),helper.make_node('Add',['branch',INPUT],['joined']),helper.make_node('Identity',['joined'],[OUTPUT])], 'cut-test',[helper.make_tensor_value_info(INPUT,TensorProto.FLOAT,[1])],[helper.make_tensor_value_info(OUTPUT,TensorProto.FLOAT,[1])])
    assert not full_cut(g,'branch') and full_cut(g,'joined') and full_cut(g,INPUT)
    # Surface equality of CLS is insufficient to infer complete state equality.
    a=np.array([[[1.],[2.]]],dtype=np.float32);b=np.array([[[1.],[3.]]],dtype=np.float32)
    assert equals_per_sample(a[:,0],b[:,0]).tolist()==[True] and equals_per_sample(a,b).tolist()==[False]
    z=np.array([[0.,1.]],dtype=np.float32);zz=np.array([[1.,0.]],dtype=np.float32)
    assert earliest_full_cut((z,a),(z,a))[0].tolist()==[0]
    try:earliest_full_cut((z,a),(zz,a))
    except ValueError:pass
    else:raise AssertionError('invalid suffix equality accepted')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=pathlib.Path);p.add_argument('--results-dir',type=pathlib.Path,default=pathlib.Path('results'));p.add_argument('--self-test',action='store_true');p.add_argument('--verify-repeat',action='store_true');args=p.parse_args();self_test()
    if args.self_test:print('graph-cut, residual bypass, CLS-only and suffix invariance fixtures passed');return
    ids,excluded=split(args.results_dir);blob,m=load_model(args.inputs);images,labels=load_mnist(load_file('t10k-images-idx3-ubyte.gz',args.inputs),load_file('t10k-labels-idx1-ubyte.gz',args.inputs));result=audit(blob,m,images,labels,ids,excluded)
    if args.verify_repeat and result!=audit(blob,m,images,labels,ids,excluded):raise ValueError('full runtime audit repeat mismatch')
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
