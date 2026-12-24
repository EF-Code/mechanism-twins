"""Frozen-model boundary observability and paired numerical residual audit.

Ordinary MNIST pixels, two public fixed classifiers, global brightness only.
No training, targeted inputs, changing model parameters, or semantic claims.
"""
from __future__ import annotations
import argparse,bisect,hashlib,itertools,json,math,pathlib,urllib.request
from fractions import Fraction
import numpy as np
from frozen_cnn_floor import load_cnn, load_file, MODEL_FILE, MODEL_SHA, REVISION as CNN_REVISION, conv, pool, forward as cnn_forward
from observability import fit_paired_bound, decision_masks
from frozen_mnist_floor import FILES as MLP_FILES, REVISION as MLP_REVISION, load_weights, load_mnist, margin, forward as mlp_forward, LAYERS, TOLERANCE

N=128;COHORTS=4;SEED=82347;CHUNK=32;ALPHA=.05
# Each signed fraction denotes darkening if positive, clipped brightening if negative.
BREAK=Fraction(1,65536)
DOSES=(('identical',Fraction(0)),('dark_0.001pct',Fraction(1,100000)),('bright_0.001pct',Fraction(-1,100000)),('below_break',BREAK*Fraction(31,32)),('at_break',BREAK),('above_break',BREAK*Fraction(33,32)),('dark_0.002pct',Fraction(1,50000)),('dark_0.01pct',Fraction(1,10000)),('dark_0.1pct',Fraction(1,1000)),('dark_1pct',Fraction(1,100)))
REGIMES=tuple(itertools.product(('float16','float32'),repeat=3))
BOUNDARIES=('input','hidden1_consumed','hidden2_consumed')


def exact_alphabet():
    # Nonnegative IEEE binary16 encodings from +0 through 1.0 inclusive;
    # each converts exactly to binary64 and hence to Fraction.
    values=tuple(Fraction(float(v)) for v in np.arange(0,0x3c01,dtype=np.uint16).view(np.float16))
    def round_index(x):
        if x<0 or x>1:raise ValueError('out of bounded pixel domain')
        hi=bisect.bisect_left(values,x)
        if hi==0 or values[hi]==x:return hi
        lo=hi-1;a=x-values[lo];b=values[hi]-x
        if a<b:return lo
        if b<a:return hi
        return lo if lo%2==0 else hi
    p=tuple(Fraction(i,255) for i in range(256));base=tuple(round_index(x) for x in p)
    dark=[];bright=[]
    for i,(x,k) in enumerate(zip(p,base)):
        if x>0 and k>0:
            t=1-(values[k]+values[k-1])/(2*x)
            dark.append((t,i,(k-1)%2==0))
        if 0<x<1 and k+1<len(values):
            t=(values[k]+values[k+1])/(2*x)-1
            bright.append((t,i,(k+1)%2==0))
    dmin=min(t for t,_,_ in dark);bmin=min(t for t,_,_ in bright)
    assert dmin==BREAK
    rows=[]
    for name,d in DOSES:
        codes=[i for i,(x,k) in enumerate(zip(p,base)) if round_index(min(Fraction(1),max(Fraction(0),x*(1-d))))!=k]
        fp=np.arange(256,dtype=np.float64)/255.;approx=np.flatnonzero(fp.astype(np.float16)!=np.clip(fp*(1-float(d)),0,1).astype(np.float16)).tolist()
        rows.append({'condition':name,'darkening_fraction_exact':str(d),'rational_binary16_changed_levels':codes,'actual_float64_preprocessing_changed_levels':approx,'agreement':codes==approx})
    return {'darkening_infimum':str(dmin),'darkening_first_tie_levels':[i for t,i,changed in dark if t==dmin and changed],'brightening_infimum':str(bmin),'brightening_first_tie_levels':[i for t,i,changed in bright if t==bmin and changed],'rows':rows}


def load_models(inputs):
    blob=load_file(MODEL_FILE,inputs);weights=load_cnn(blob)
    if inputs is not None:mlp_blob=(inputs/'mlp.safetensors').read_bytes()
    else:
        with urllib.request.urlopen(MLP_FILES['model'][0],timeout=60) as f:mlp_blob=f.read()
    if hashlib.sha256(mlp_blob).hexdigest()!=MLP_FILES['model'][1]:raise ValueError('MLP input digest mismatch')
    return {'cnn':weights,'mlp':load_weights(mlp_blob)}


def forward(model,raw,weights,input_dtype,weight_dtype,activation_dtype,compute,dose):
    # Retain the ACTUAL storage tensors immediately consumed by each block.
    w={k:v.astype(weight_dtype).astype(compute) for k,v in weights.items()}
    out=[];consumed=[[],[],[]]
    for start in range(0,len(raw),CHUNK):
        q=np.clip(raw[start:start+CHUNK].astype(np.float64)/255.*(1-float(dose)),0,1)
        if model=='cnn':
            a=q.reshape(-1,1,28,28).astype(input_dtype);consumed[0].append(a)
            x=pool(np.maximum(conv(a.astype(compute),w['Parameter5'])+w['Parameter6'],0),2)
            b=x.astype(activation_dtype);consumed[1].append(b)
            x=pool(np.maximum(conv(b.astype(compute),w['Parameter87'])+w['Parameter88'],0),3)
            c=x.reshape(len(a),256).astype(activation_dtype);consumed[2].append(c)
            z=c.astype(compute) @ w['Parameter193'].reshape(256,10)+w['Parameter194']
        elif model=='mlp':
            a=((q-.1307)/.3081).astype(input_dtype);consumed[0].append(a)
            b=np.maximum(a.astype(compute)@w['input_layer.weight'].T+w['input_layer.bias'],0).astype(activation_dtype);consumed[1].append(b)
            c=np.maximum(b.astype(compute)@w['mid_layer.weight'].T+w['mid_layer.bias'],0).astype(activation_dtype);consumed[2].append(c)
            z=c.astype(compute)@w['output_layer.weight'].T+w['output_layer.bias']
        else:raise ValueError('unknown checkpoint')
        out.append(z)
    result=np.concatenate(out,axis=0),tuple(np.concatenate(v,axis=0) for v in consumed)
    if not all(np.isfinite(v).all() for v in (result[0],*result[1])):raise ValueError('nonfinite tensor')
    return result


def equals_per_sample(x,y):
    if x.dtype!=y.dtype or x.shape!=y.shape or not len(x):raise ValueError('incomparable boundary tensors')
    a=np.ascontiguousarray(x).view(np.uint8).reshape(len(x),-1)
    b=np.ascontiguousarray(y).view(np.uint8).reshape(len(y),-1)
    return np.all(a==b,axis=1)


def earliest_equal(base,changed):
    first=np.full(len(base[0]),-1,dtype=np.int8);equal=[]
    for j,(x,y) in enumerate(zip(base[1],changed[1])):
        same=equals_per_sample(x,y);equal.append(same)
        if j and np.any(equal[j-1]&~same):raise ValueError('same consumed tensor produced differing downstream tensor')
        first[(first<0)&same]=j
    same_logits=equals_per_sample(base[0],changed[0]);erased=first>=0
    if np.any(erased&~same_logits):raise ValueError('deterministic suffix equality invariant violated')
    return first,same_logits


def qrank(scores):
    k=math.ceil((len(scores)+1)*(1-ALPHA))
    if not np.isfinite(scores).all():raise ValueError('invalid calibration residual')
    if k>len(scores):return math.inf
    return max(TOLERANCE,float(np.sort(scores)[k-1]))


def assess(delta,truth,residual,survivor,q):
    # All intervals assessed on survivors only. q=None in JSON represents infinity.
    masks=decision_masks(delta,survivor,q)
    resolved=masks['resolved_positive']|masks['resolved_negative']
    correct=resolved&(np.abs(truth)>1e-12)&(np.sign(delta)==np.sign(truth))
    return {'threshold':q if math.isfinite(q) else None,'survivors':int(survivor.sum()),'interval_misses':int((survivor&(residual>q)).sum()),'resolved':int(resolved.sum()),'correct_sign':int(correct.sum()),'wrong_or_reference_zero':int((resolved&~correct).sum()),'indeterminate':int((survivor&~resolved).sum())}


def split(cwd):
    prior=json.loads((cwd/'frozen_mnist_floor.json').read_text());unc=json.loads((cwd/'frozen_mnist_uncertainty.json').read_text());cnn=json.loads((cwd/'frozen_cnn_floor.json').read_text())
    used=set(prior['calibration_indices']+prior['held_indices']+unc['sample_indices']+cnn['sample_indices'])
    if len(used)!=3584:raise ValueError('unexpected previous-index set')
    pool=np.setdiff1d(np.arange(10000),list(sorted(used)));ids=np.random.default_rng(SEED).permutation(pool)[:N*2*COHORTS]
    assert len(set(ids))==len(ids) and not set(ids)&used
    return ids,sorted(used)


def check_forward(models,images,ids):
    x=images[ids[:CHUNK]];checks=[]
    for model,w in models.items():
        for s in ('float16','float32'):
            for d in (0.,.01):
                z=forward(model,x,w,s,s,s,'float32',d)[0].astype(np.float64)
                old=cnn_forward(x,w,s,'float32',d)[0] if model=='cnn' else mlp_forward(x,w,s,'float32',d)
                if not np.array_equal(z,old):raise ValueError(f'prior arithmetic mismatch {model} {s} {d}')
                checks.append({'model':model,'storage':s,'dose':d,'n':len(x),'max_abs_difference':0.})
    return checks


def audit(models,images,labels,ids,excluded):
    checks=check_forward(models,images,ids);rows=[];invariance_checks=0
    for model,w in models.items():
        for cohort,index in enumerate(ids.reshape(COHORTS,2*N)):
            x=images[index];y=labels[index]
            # Store only the reference scalar, not raw states or image data.
            ref={name:margin(forward(model,x,w,'float64','float64','float64','float64',d)[0],y) for name,d in DOSES}
            for i,wd,a in REGIMES:
                base=forward(model,x,w,i,wd,a,'float32',Fraction(0));m0=margin(base[0].astype(np.float64),y)
                single_q=qrank(np.abs(m0[:N]-ref['identical'][:N]))
                for name,d in DOSES:
                    change=forward(model,x,w,i,wd,a,'float32',d)
                    first,output_equal=earliest_equal(base,change);erased=first>=0;survivor=~erased
                    invariance_checks+=int(erased.sum())
                    truth=ref[name]-ref['identical'];delta=margin(change[0].astype(np.float64),y)-m0;residual=np.abs(delta-truth)
                    q_all=qrank(residual[:N]);q_survive=fit_paired_bound(delta[:N],truth[:N],survivor[:N],alpha=ALPHA,floor=TOLERANCE).radius
                    e=erased[N:];s=survivor[N:];t=truth[N:];m=delta[N:];r=residual[N:]
                    rows.append({'model':model,'cohort':cohort,'input_storage':i,'weight_storage':wd,'activation_storage':a,'condition':name,'darkening_fraction':float(d),'cal_n':N,'held_n':N,'cal_survivors':int(survivor[:N].sum()),'held_erased_at':{b:int((first[N:]==j).sum()) for j,b in enumerate(BOUNDARIES)},'held_erased_reference_nonzero':int((e&(np.abs(t)>1e-12)).sum()),'held_output_equal_without_erasure':int((output_equal[N:]&s).sum()),'held_reference_mean_abs':float(np.mean(np.abs(t))),'held_paired_mae':float(r.mean()),'methods':{k:assess(m,t,r,s,q) for k,q in [('transferred_single_rank',single_q),('matched_paired_all_rank',q_all),('matched_paired_survivor_rank',q_survive)]}})
    return {'protocol':'precision-aware-observability-v1','seed':SEED,'per_split':N,'cohorts':COHORTS,'alpha':ALPHA,'chunk':CHUNK,'numpy':np.__version__,'checkpoint_revisions':{'cnn':CNN_REVISION,'mlp':MLP_REVISION},'checkpoint_sha256':{'cnn':MODEL_SHA,'mlp':MLP_FILES['model'][1]},'data_sha256':{k:MLP_FILES[k][1] for k in ('images','labels')},'prior_excluded_indices':excluded,'sample_indices':ids.tolist(),'prior_arithmetic_check':checks,'exact_input_alphabet':exact_alphabet(),'erased_suffix_invariance_checks_cal_and_held':invariance_checks,'rows':rows}


def self_test():
    e=exact_alphabet();r={z['condition']:z for z in e['rows']}
    assert r['dark_0.001pct']['rational_binary16_changed_levels']==[]
    assert r['bright_0.001pct']['rational_binary16_changed_levels']==[175,207,239]
    assert len(r['at_break']['rational_binary16_changed_levels'])==10 and len(r['dark_0.002pct']['rational_binary16_changed_levels'])==20
    assert qrank(np.zeros(18))==math.inf and qrank(np.zeros(19))==TOLERANCE
    a=np.array([[0.,1.],[0.,-0.]],dtype=np.float16);b=np.array([[0.,1.],[0.,0.]],dtype=np.float16)
    assert equals_per_sample(a,b).tolist()==[True,False]
    # A scalar-margin match cannot substitute for full stored-tensor equality.
    before=(np.array([[1.,0.],[1.,0.]],dtype=np.float32),(a,a,a));after=(np.array([[1.,0.],[0.,1.]],dtype=np.float32),(b,b,b));first,_=earliest_equal(before,after);assert first.tolist()==[0,-1]
    try:earliest_equal(before,(np.array([[0.,1.],[1.,0.]],dtype=np.float32),(b,b,b)))
    except ValueError:pass
    else:raise AssertionError('suffix invariant was not enforced')
    m=assess(np.array([1.,-1.,0.]),np.array([1.,1.,1.]),np.array([0.,2.,1.]),np.array([True,True,False]),.2);assert m['correct_sign']==1 and m['wrong_or_reference_zero']==1 and m['interval_misses']==1 and m['indeterminate']==0


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=pathlib.Path);p.add_argument('--results-dir',type=pathlib.Path,default=pathlib.Path('results'));p.add_argument('--self-test',action='store_true');p.add_argument('--verify-repeat',action='store_true');args=p.parse_args();self_test()
    if args.self_test:print('Exact binary16 midpoint, bitwise equality, suffix invariant and rank tests passed');return
    ids,excluded=split(args.results_dir);models=load_models(args.inputs);images,labels=load_mnist(load_file('t10k-images-idx3-ubyte.gz',args.inputs),load_file('t10k-labels-idx1-ubyte.gz',args.inputs))
    result=audit(models,images,labels,ids,excluded)
    if args.verify_repeat and result!=audit(models,images,labels,ids,excluded):raise ValueError('full repeat mismatch')
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
