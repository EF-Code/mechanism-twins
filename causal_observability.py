"""Known-route regression twins: causal measurement, not model optimization."""
from __future__ import annotations
import argparse, itertools, json, math
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto, numpy_helper
from transformer_observability import session, equals_per_sample
from observability import fit_paired_bound

K=np.array([.25,.5,.75],dtype=np.float32)
DOSES=(0.,2**-16,2**-12,2**-8,2**-4)
REGIMES=tuple(itertools.product(('float16','float32'),repeat=2))
ROUTES=('A','B','mean'); N=512; EPS=1e-8
SEEDS=(74201,74209,74219,74231)

def fit(seed):
    rng=np.random.default_rng(seed)
    x=rng.uniform(0,1,2048)
    h=np.maximum(x[:,None]-K,0.)
    y=.5+h@np.array([.4,.3,.2])+rng.normal(0,.002,len(x))
    w=np.linalg.lstsq(np.c_[np.ones(len(x)),h],y,rcond=None)[0].astype(np.float32)
    if not np.all(w[1:]>0):raise ValueError('positive slopes required')
    return w

def graph(route,regime,w):
    inp,hidden=regime; ns=[]; init=[]
    def const(name,a):
        init.append(numpy_helper.from_array(np.asarray(a,dtype=np.float32),name))
    def node(op,src,dest,**kw):ns.append(helper.make_node(op,src,[dest],**kw))
    def stored(src,dest,prec):
        if prec=='float16':
            node('Cast',[src],dest+'_half',to=TensorProto.FLOAT16)
            node('Cast',[dest+'_half'],dest,to=TensorProto.FLOAT)
        else:node('Identity',[src],dest)
    for name in ('A','B'):stored(name,name+'_stored',inp)
    if route=='mean':
        const('half',.5);node('Add',['A_stored','B_stored'],'sum')
        node('Mul',['sum','half'],'route')
    else:node('Identity',[route+'_stored'],'route')
    stored('route','z',hidden);const('knots',K)
    node('Sub',['z','knots'],'diff');node('Relu',['diff'],'relu')
    stored('relu','h',hidden);const('w',w[1:,None]);const('bias',w[0])
    node('MatMul',['h','w'],'linear');node('Add',['linear','bias'],'y')
    inpinfo=[helper.make_tensor_value_info(n,TensorProto.FLOAT,['batch',1]) for n in ('A','B')]
    outinfo=[helper.make_tensor_value_info(n,TensorProto.FLOAT,['batch',d]) for n,d in [('A_stored',1),('B_stored',1),('z',1),('h',3),('y',1)]]
    g=helper.make_graph(ns,'route-regressor',inpinfo,outinfo,init)
    m=helper.make_model(g,opset_imports=[helper.make_opsetid('',17)],ir_version=9)
    onnx.checker.check_model(m)
    # Check actual topology rather than deriving reachability from the label.
    def reached(start,cut=()):
        seen={start}-set(cut)
        for n in g.node:
            if any(v in seen for v in n.input):seen.update(set(n.output)-set(cut))
        return 'y' in seen
    for name in ('A','B'):
        expected=route in (name,'mean')
        if reached(name)!=expected:raise ValueError('route mismatch')
        if any(reached(name,cut) for cut in [('A_stored','B_stored'),('z',),('h',)]):raise ValueError('incomplete graph cut')
    return session(m.SerializeToString()),{a:reached(a) for a in ('A','B')}

def forward(run,regime,a,b):
    feeds={n:v.astype(np.float32).reshape(-1,1) for n,v in [('A',a),('B',b)]}
    zs=tuple(v.copy() for v in run.run(None,feeds))
    for i,n in enumerate(('A','B')):
        v=feeds[n]
        expected=v.astype(np.float16).astype(np.float32) if regime[0]=='float16' else v
        if not np.array_equal(zs[i].view(np.uint32),expected.view(np.uint32)):raise ValueError('input instrumentation mismatch')
    if not all(np.isfinite(v).all() for v in zs):raise ValueError('nonfinite')
    return zs

def oracle(route,w,a,b):
    # Independent scalar evaluator; no ONNX or graph instrumentation.
    return np.asarray([float(w[0])+sum(float(w[i+1])*max(z-float(k),0.) for i,k in enumerate(K)) for z in (a if route=='A' else b if route=='B' else (a+b)/2)])

def cuts(before,after):
    eq=[equals_per_sample(before[0],after[0])&equals_per_sample(before[1],after[1])]
    eq.extend(equals_per_sample(a,b) for a,b in zip(before[2:],after[2:]))
    for a,b in zip(eq,eq[1:]):
        if np.any(a&~b):raise ValueError('suffix invariant violated')
    first=np.full(len(eq[0]),-1)
    for j,same in enumerate(eq[:-1]):first[(first<0)&same]=j
    return first

def interval(measured,q):
    absd=np.abs(measured);r=np.full(len(absd),-1,dtype=np.int8)
    r[absd>q+EPS]=1
    r[absd+q<=EPS]=0
    return r

def score(pred,truth):
    return dict(active_correct=int(((pred==1)&truth).sum()),active_false=int(((pred==1)&~truth).sum()),
                absent_correct=int(((pred==0)&~truth).sum()),absent_false=int(((pred==0)&truth).sum()),
                abstain=int((pred==-1).sum()))

def audit():
    rows=[]; witnesses=[];fits=[];invariants=0;parity=0.;oracle_err=0.
    for cohort,seed in enumerate(SEEDS):
        w=fit(seed);fits.append(w.tolist());rng=np.random.default_rng(seed+100000)
        x=rng.uniform(.05,.95,2*N);sign=rng.choice([-1.,1.],2*N)
        for regime in REGIMES:
            native={}
            for route in ROUTES:
                run,path=graph(route,regime,w);base=forward(run,regime,x,x);native[route]=base[-1]
                ref=oracle(route,w,x,x)
                if regime==('float32','float32'):
                    parity=max(parity,float(np.max(np.abs(base[-1].ravel()-ref))))
                    if parity>1e-6:raise ValueError('reference parity failed')
                for varied,dose in itertools.product(('A','B'),DOSES):
                    v=x+sign*dose
                    a,b=(v,x) if varied=='A' else (x,v)
                    changed=forward(run,regime,a,b)
                    delta=(changed[-1].astype(np.float64)-base[-1].astype(np.float64)).ravel()
                    reference=oracle(route,w,a,b)-ref;truth=np.abs(reference)>EPS
                    # Independently integrate the piecewise constant derivative.
                    scale=1. if route==varied else .5 if route=='mean' else 0.
                    endpoint=x+scale*sign*dose;lo=np.minimum(x,endpoint);hi=np.maximum(x,endpoint)
                    lengths=np.maximum(hi[:,None]-np.maximum(lo[:,None],K),0.)
                    integrated=np.sign(endpoint-x)*(lengths@w[1:].astype(np.float64))
                    oracle_err=max(oracle_err,float(np.max(np.abs(integrated-reference))))
                    if oracle_err>1e-14 or not np.array_equal(np.abs(integrated)>EPS,truth):raise ValueError('independent causal oracle disagrees')
                    first=cuts(base,changed);surv=first<0;invariants+=int((~surv).sum())
                    if dose==0 and not np.all(first==0):raise ValueError('sham mismatch')
                    if not path[varied] and (np.any(truth) or np.any(delta!=0)):raise ValueError('structural oracle conflict')
                    if np.any((~surv)&(delta!=0)):raise ValueError('erasure conflict')
                    q1=fit_paired_bound(delta[:N],reference[:N],np.ones(N,dtype=bool),floor=0.).radius
                    q2=fit_paired_bound(delta[:N],reference[:N],surv[:N],floor=0.).radius
                    d=delta[N:]; t=truth[N:]; s=surv[N:]; f=first[N:]
                    p1=interval(d,q1);p2=interval(d,q2);p2[~s]=-1
                    g1=p1.copy();g2=p2.copy();go=np.full(N,-1)
                    if not path[varied]:g1[:]=g2[:]=go[:]=0
                    methods={'naive_nonzero':(np.abs(d)>EPS).astype(int),'paired_all':p1,'paired_survivor':p2,'topology_paired_all':g1,'topology_paired_survivor':g2,'topology_only':go}
                    rows.append(dict(cohort=cohort,route=route,regime=regime,varied=varied,dose=dose,n=N,path=path[varied],
                         reference_active=int(t.sum()),ref_active_erased=int((t&~s).sum()),ref_zero_erased=int((~t&~s).sum()),
                         earliest={k:int((f==j).sum()) for j,k in enumerate(('input','joined','hidden'))},
                         interval_all=None if math.isinf(q1) else q1,interval_survivor=None if math.isinf(q2) else q2,
                         all_interval_misses=int((np.abs(d-reference[N:])>q1).sum()),survivor_interval_misses=int((s&(np.abs(d-reference[N:])>q2)).sum()),held_survivors=int(s.sum()),
                         metrics={k:score(p,t) for k,p in methods.items()}))
                # Same route/dose and same observed states, but distinct oracle effects.
                if regime[0]=='float16' and route in ('A','B','mean'):
                    edge=np.array([.25-2**-18,.25+2**-18])
                    v=edge+2**-19; a,b=(v,edge) if route!='B' else (edge,v)
                    before=forward(run,regime,edge,edge);after=forward(run,regime,a,b)
                    if not all(np.array_equal(z[0],z[1]) for z in before+after):raise ValueError('collision not identical')
                    tr=oracle(route,w,a,b)-oracle(route,w,edge,edge)
                    if not (abs(tr[0])<=EPS and abs(tr[1])>EPS):raise ValueError('collision oracle failed')
                    witnesses.append(dict(cohort=cohort,regime=regime,route=route,reference=tr.tolist(),same_stored_input_and_all_states=True))
            if not all(np.array_equal(native['A'],native[r]) for r in ('B','mean')):raise ValueError('observational twins not equal')
    return dict(protocol='known-route-causal-observability-v1',numpy=np.__version__,onnx=onnx.__version__,onnxruntime=ort.__version__,provider='CPUExecutionProvider',reference_parity_max=parity,oracle_integral_max_error=oracle_err,seeds=SEEDS,fit_weights=fits,n_per_split=N,eps=EPS,exact_suffix_checks=invariants,collision_witnesses=witnesses,rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--verify-repeat',action='store_true');a=p.parse_args()
    r=audit()
    if a.verify_repeat and r!=audit():raise ValueError('repeat mismatch')
    print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main()
