"""Descriptive circuit fidelity in frozen benign relational networks."""
from __future__ import annotations
import argparse,hashlib,itertools,json
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper,numpy_helper,TensorProto
from transformer_observability import session
from semantic_causal import SCENES,X,R,CELL,LOOKUP,D,PROGRAMS,fit,initial,labels
SEEDS=(83001,83003,83009)
TOL=1e-9
EDGES=((0,1),(2,3),(0,2),(1,3)) # shape at C=0,1; color at S=0,1
NAMES=('shape_c0','shape_c1','color_s0','color_s1')
def split(fold):
    offsets=(SCENES[:,2]-SCENES[:,0])%D
    cal=np.flatnonzero(offsets==2*fold);held=np.flatnonzero(offsets==2*fold+1)
    train=np.flatnonzero((offsets!=2*fold)&(offsets!=2*fold+1))
    assert len(train)==864 and len(cal)==len(held)==216
    return train,cal,held
def rects(ids):
    left=sorted(set((SCENES[i,0],SCENES[i,2]) for i in ids));out=[];allowed=set(ids)
    for sh,co in left:
        for rs,rc in itertools.product(range(D),repeat=2):
            if rs==sh or rc==co:continue
            q=[LOOKUP[(sh,a,co,b)] for a,b in [(rs,rc),(sh,rc),(rs,co),(sh,co)]]
            if not set(q)<=allowed:raise ValueError('partial rectangle')
            assert R[q].tolist()==[[False,False],[True,False],[False,True],[True,True]]
            for a,b in EDGES:assert (SCENES[q[a]]!=SCENES[q[b]]).sum()==1
            out.append(q)
    assert len(out)==150
    return np.array(out)
def forward(p,x):
    z1=x@p[0]+p[1];h1=np.maximum(z1,0);z2=h1@p[2]+p[3];h2=np.maximum(z2,0);y=(h2@p[4]+p[5]).ravel()
    return z1,h1,z2,h2,y
def independent_runtime(p,v):
    nodes=[];initializers=[]
    for i in range(3):
        w,b=p[2*i:2*i+2];initializers.extend([numpy_helper.from_array(w,'w'+str(i)),numpy_helper.from_array(b,'b'+str(i))])
        source='x' if i==0 else 'h'+str(i)
        nodes.extend([helper.make_node('MatMul',[source,'w'+str(i)],['m'+str(i)]),helper.make_node('Add',['m'+str(i),'b'+str(i)],['z'+str(i)])])
        if i<2:nodes.append(helper.make_node('Relu',['z'+str(i)],['h'+str(i+1)]))
    info=lambda name,d:helper.make_tensor_value_info(name,TensorProto.DOUBLE,['batch',d])
    g=helper.make_graph(nodes,'frozen-relational-audit',[info('x',24)],[info('h1',48),info('h2',24),info('z2',1)],initializers)
    m=helper.make_model(g,opset_imports=[helper.make_opsetid('',17)],ir_version=9);onnx.checker.check_model(m)
    result=session(m.SerializeToString()).run(None,{'x':X})
    errs=[float(np.max(np.abs(result[0]-v[1]))),float(np.max(np.abs(result[1]-v[3]))),float(np.max(np.abs(result[2].ravel()-v[4])))]
    if max(errs)>TOL or not np.array_equal(result[2].ravel()>0,v[4]>0):raise ValueError('independent ORT reference mismatch')
    return max(errs),result[2].ravel()
def secant(z0,z1,h0,h1):
    dz=z1-z0;out=(z0>0).astype(float);np.divide(h1-h0,dz,out=out,where=dz!=0)
    if not np.all(np.isfinite(out)) or np.any(out < -TOL) or np.any(out > 1+TOL):raise ValueError('invalid ReLU multiplier')
    return out
def graph(p,v,a,b):
    z1,h1,z2,h2,y=v
    s1=secant(z1[a],z1[b],h1[a],h1[b]);s2=secant(z2[a],z2[b],h2[a],h2[b])
    dx=X[b]-X[a];dh1=h1[b]-h1[a];dh2=h2[b]-h2[a];dy=y[b]-y[a]
    w3=p[4].ravel()
    edge=dh1[:,:,None]*p[2][None,:,:]*s2[:,None,:]*w3[None,None,:]
    a1=edge.sum(2);a2=dh2*w3
    input_flow=dx[:,:,None]*p[0][None,:,:]*s1[:,None,:]*((s2*w3)@p[2].T)[:,None,:]
    a0=input_flow.sum(2)
    errors=[np.max(np.abs(edge.sum(1)-a2)),np.max(np.abs(input_flow.sum(1)-a1)),*[np.max(np.abs(t.sum(1)-dy)) for t in (a0,a1,a2)]]
    if max(errors)>TOL:raise ValueError('contribution conservation failure')
    base_full=((dx@p[0])*(z1[a]>0))@p[2];base_full=(base_full*(z2[a]>0))@w3
    return dict(dh1=dh1,truth=dy,a1=a1,a2=a2,s2=s2,base_full=base_full,max_error=float(max(errors)))
def measure(pred,target,base_y,expected):
    err=np.abs(pred-target);actual=(base_y+target>0);label=(base_y+pred>0)
    sign=lambda a:np.where(a>TOL,1,np.where(a< -TOL,-1,0))
    return dict(n=len(pred),mae=float(err.mean()),sum_abs=float(err.sum()),max_abs=float(err.max()),sign_correct=int((sign(pred)==sign(target)).sum()),
        endpoint_correct=int((label==actual).sum()),oracle_label_correct=int((label==expected).sum()),actual_label_correct=int((actual==expected).sum()))
def run():
    models=[];transport=[];interaction=[];max_error=0.;runtime_error=0.;runtime_trace_error=0.;count=0;fold_records=[]
    for fold,seed in enumerate(SEEDS):
        tr,ca,he=split(fold);c=rects(ca);r=rects(he)
        fold_records.append(dict(fold=fold,train_indices=tr.tolist(),cal_indices=ca.tolist(),held_indices=he.tolist(),cal_rectangles=c.tolist(),held_rectangles=r.tolist()))
        for model in PROGRAMS+('random',):
            program='shape' if model=='random' else model
            p=initial(seed) if model=='random' else fit(seed,program,tr)
            v=forward(p,X);z1,h1,z2,h2,y=v;rt_error,rt_y=independent_runtime(p,v);runtime_error=max(runtime_error,rt_error);truth=labels(program,R);pred=y>0
            correct=(pred[r]==truth[r]);model_record=dict(fold=fold,seed=seed,model=model,program=program,held_accuracy=int((pred[he]==truth[he]).sum()),held_n=len(he),
                macro_cells={str(k):[int((pred[he[CELL[he]==k]]==truth[he[CELL[he]==k]]).sum()),int((CELL[he]==k).sum())] for k in range(4)},fully_correct_rectangles=int(correct.all(1).sum()),rectangles=len(r),
                weights_sha256=hashlib.sha256(b''.join(t.tobytes() for t in p)).hexdigest())
            models.append(model_record)
            calg=[graph(p,v,c[:,a],c[:,b]) for a,b in EDGES];heldg=[graph(p,v,r[:,a],r[:,b]) for a,b in (*EDGES,(0,3))]
            for g,(a,b) in zip(heldg,(*EDGES,(0,3))):
                runtime_trace_error=max(runtime_trace_error,float(np.max(np.abs(g['a1'].sum(1)-(rt_y[r[:,b]]-rt_y[r[:,a]])))))
            if runtime_trace_error>TOL:raise ValueError('trace does not match independent runtime')
            sham=graph(p,v,he,he)
            if any(np.any(sham[k]!=0) for k in ('a1','a2','truth')):raise ValueError('sham not exactly zero')
            max_error=max(max_error,sham['max_error'],*(g['max_error'] for g in calg+heldg));count+=len(he)+len(c)*len(calg)+len(r)*len(heldg)
            q=y[r];ii=q[:,3]-q[:,1]-q[:,2]+q[:,0]
            lab=truth[r];label_ii=lab[:,3]-lab[:,1]-lab[:,2]+lab[:,0]
            expected=1 if program=='and' else -1 if program=='or' else 0
            if not np.all(label_ii==expected):raise ValueError('oracle interaction wrong')
            ip=pred[r].astype(int);obs_ii=ip[:,3]-ip[:,1]-ip[:,2]+ip[:,0]
            a=heldg[1]['a1']-heldg[0]['a1'];b=heldg[3]['a1']-heldg[2]['a1']
            a2=heldg[1]['a2']-heldg[0]['a2'];b2=heldg[3]['a2']-heldg[2]['a2']
            errs=[np.max(np.abs(a.sum(1)-ii)),np.max(np.abs(b.sum(1)-ii)),np.max(np.abs(a2-b2))]
            if max(errs)>TOL:raise ValueError('factorial conservation failure')
            max_error=max(max_error,*errs);distance=np.sum(np.abs(a-b),axis=1);denom=np.sum(np.abs(a)+np.abs(b),axis=1);norm=distance/np.maximum(denom,1e-15)
            local_joint=heldg[4]['base_full'];actual_joint=heldg[4]['truth'];add=heldg[0]['truth']+heldg[2]['truth']
            # First correct rectangle with distinct traces: deterministic illustrative witness.
            eligible=np.flatnonzero(correct.all(1)&(distance>TOL));witness=None
            if len(eligible):
                k=int(eligible[0]);witness=dict(indices=r[k].tolist(),scenes=SCENES[r[k]].tolist(),logits=q[k].tolist(),label_interaction=int(label_ii[k]),logit_interaction=float(ii[k]),shape_path=a[k].tolist(),color_path=b[k].tolist(),l1_disagreement=float(distance[k]))
            interaction.append(dict(fold=fold,model=model,n=len(r),label_interaction_correct=int((obs_ii==label_ii).sum()),fully_correct_rectangles=int(correct.all(1).sum()),
                correct_rectangles_nonzero_logit_interaction=int((correct.all(1)&(np.abs(ii)>TOL)).sum()),logit_interaction_mean_abs=float(np.abs(ii).mean()),logit_interaction_median_abs=float(np.median(np.abs(ii))),
                first_hidden_disagreement=int((distance>TOL).sum()),correct_rectangles_disagreement=int((correct.all(1)&(distance>TOL)).sum()),
                first_correct_witness=witness,median_l1_disagreement=float(np.median(distance)),median_normalized_disagreement=float(np.median(norm)),max_last_hidden_disagreement=float(np.max(np.abs(a2-b2))),
                local_joint_mae=float(np.abs(local_joint-actual_joint).mean()),additive_joint_mae=float(np.abs(add-actual_joint).mean()),))
            w3=p[4].ravel()
            for i,(a,b) in enumerate(EDGES):
                g=heldg[i];delta=g['dh1'];t=g['truth'];base=y[r[:,a]];expected_labels=truth[r[:,b]];pre_delta=delta@p[2]
                context_gate=calg[i]['s2'].mean(0);pooled_gate=np.concatenate([calg[i//2*2]['s2'],calg[i//2*2+1]['s2']]).mean(0)
                other=i^1
                methods={'zero':np.zeros(len(r)),'local_base_gate':(pre_delta*(z2[r[:,a]]>0))@w3,
                    'pooled_cal_graph':(pre_delta*pooled_gate)@w3,'context_cal_graph':(pre_delta*context_gate)@w3,
                    'context_cal_scalar':np.full(len(r),calg[i]['truth'].mean()),
                    'same_rectangle_other_context':(pre_delta*heldg[other]['s2'])@w3,
                    'same_rectangle_other_scalar':heldg[other]['truth']}
                transport.append(dict(fold=fold,model=model,edge=NAMES[i],full_input_local=measure(g['base_full'],t,base,expected_labels),
                    methods={name:measure(p0,t,base,expected_labels) for name,p0 in methods.items()}))
    return dict(protocol='semantic-circuit-fidelity-v1',numpy=np.__version__,onnx=onnx.__version__,onnxruntime=ort.__version__,runtime_max_error=runtime_error,runtime_trace_max_error=runtime_trace_error,seeds=SEEDS,folds=fold_records,models=models,trace_checks=count,max_conservation_error=float(max_error),transport=transport,interaction=interaction)
def main():
    a=argparse.ArgumentParser();a.add_argument('--verify-repeat',action='store_true');args=a.parse_args()
    r=run()
    if args.verify_repeat and r!=run():raise ValueError('repeat mismatch')
    print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main()
