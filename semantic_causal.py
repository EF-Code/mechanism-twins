"""Test semantic causal hypotheses on frozen toy relational classifiers."""
from __future__ import annotations
import argparse, itertools, json
import numpy as np

D=6; SEEDS=(82101,82103,82109); PROGRAMS=('shape','color','and','or')
SCENES=np.array(list(itertools.product(range(D),repeat=4)))
X=np.eye(D)[SCENES].reshape(len(SCENES),4*D)
R=np.stack([SCENES[:,0]==SCENES[:,1],SCENES[:,2]==SCENES[:,3]],axis=1)
CELL=2*R[:,0].astype(int)+R[:,1]
LOOKUP={tuple(s):i for i,s in enumerate(SCENES)}

def labels(program,r):
    a,b=r[:,0],r[:,1]
    return (a if program=='shape' else b if program=='color' else a&b if program=='and' else a|b).astype(int)

def split():
    rng=np.random.default_rng(82931);parts=[[],[],[]]
    for cell in range(4):
        ids=rng.permutation(np.flatnonzero(CELL==cell));a=int(.6*len(ids));b=a+int(.2*len(ids))
        for p,ids0 in zip(parts,(ids[:a],ids[a:b],ids[b:])):p.extend(ids0.tolist())
    ids=tuple(np.array(sorted(p)) for p in parts)
    assert len(set(np.concatenate(ids)))==len(SCENES)
    return ids

def weights(ids):
    counts=np.bincount(CELL[ids],minlength=4)
    return 1./(4*counts[CELL[ids]])

def initial(seed):
    rng=np.random.default_rng(seed)
    return [rng.normal(0,np.sqrt(2/24),(24,48)),np.zeros(48),rng.normal(0,np.sqrt(2/48),(48,24)),np.zeros(24),rng.normal(0,np.sqrt(1/24),(24,1)),np.zeros(1)]

def forward(p,x):
    w1,b1,w2,b2,w3,b3=p
    h1=np.maximum(x@w1+b1,0);h2=np.maximum(h1@w2+b2,0)
    return h1,h2,(h2@w3+b3).ravel()

def suffix(p,layer,h):
    if layer==0:h=np.maximum(h@p[2]+p[3],0)
    return (h@p[4]+p[5]).ravel()

def fit(seed,prog,train):
    p=initial(seed);m=[np.zeros_like(v) for v in p];v=[np.zeros_like(z) for z in p]
    x=X[train];y=labels(prog,R[train]);wt=weights(train)
    for t in range(1,501):
        h1,h2,z=forward(p,x)
        d=(wt*(1/(1+np.exp(-np.clip(z,-60,60)))-y))[:,None]
        d2=(d@p[4].T)*(h2>0);d1=(d2@p[2].T)*(h1>0)
        grads=[x.T@d1,d1.sum(0),h1.T@d2,d2.sum(0),h2.T@d,d.sum(0)]
        for j,g in enumerate(grads):
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            p[j]=p[j]-.015*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    assert all(np.isfinite(z).all() for z in p)
    return p

def toggles(ids,k):
    allowed=set(ids);out=[];column=1+2*k
    for base in ids:
        s=SCENES[base].copy()
        for a in range(D):
            s[column]=a;cf=LOOKUP[tuple(s)]
            if cf in allowed and R[base,k]!=R[cf,k]:
                assert np.sum(SCENES[base]!=SCENES[cf])==1 and R[base,1-k]==R[cf,1-k]
                out.append((base,cf))
    return np.array(out,dtype=int).reshape(-1,2)

def make_pairs(ids,seed=82933):
    rng=np.random.default_rng(seed);out=[]
    for k in (0,1):
        candidates={}
        for a,b in toggles(ids,k):candidates.setdefault(a,[]).append(b)
        for base in ids:
            for mode in ('toggle','sham'):
                if mode=='toggle' and base not in candidates:continue
                cf=int(rng.choice(candidates[base])) if mode=='toggle' else int(base)
                for context in ('opposite','same'):
                    pool=ids[(R[ids,k]==R[cf,k]) & ((R[ids,1-k]!=R[base,1-k]) if context=='opposite' else (R[ids,1-k]==R[base,1-k])) & (ids!=base)&(ids!=cf)]
                    if len(pool):
                        donor=int(rng.choice(pool));out.append((int(base),cf,donor,k,mode,context))
    return out

def directions(h,cal,k,seed):
    x=h[cal];y=R[cal,k].astype(float);wt=weights(cal)
    mean=np.sum(x*wt[:,None],0);xc=x-mean
    w=np.linalg.solve(xc.T@(wt[:,None]*xc)+.005*np.eye(x.shape[1]),xc.T@(wt*(y-.5)))
    p=toggles(cal,k);a,b=p.T
    dif=(h[b]-h[a])*np.where(R[b,k],1.,-1.)[:,None]
    matched=dif.mean(0)
    random=np.random.default_rng(seed).normal(size=x.shape[1])
    def unit(v):
        n=np.linalg.norm(v)
        return v/n if n else np.zeros_like(v)
    return {'probe':unit(w),'matched_difference':unit(matched),'random_rank1':unit(random)},(mean,w),len(p)

def metric(pred,oracle,natural,eligible,active):
    return dict(n=len(pred),oracle_correct=int((pred==oracle).sum()),natural_correct=int((pred==natural).sum()),eligible=int(eligible.sum()),
                eligible_correct=int(((pred==oracle)&eligible).sum()),changed=int(active.sum()),
                changed_correct=int(((pred==oracle)&active).sum()),unchanged=int((~active).sum()),
                unchanged_correct=int(((pred==oracle)&~active).sum()))

def replication_split():
    old_train,old_cal,old_held=split();rng=np.random.default_rng(82957);parts=[[],[],[]]
    for cell in range(4):
        nheld=int((CELL[old_held]==cell).sum());ncal=int((CELL[old_cal]==cell).sum())
        h=rng.permutation(old_train[CELL[old_train]==cell])[:nheld]
        remaining=rng.permutation(np.setdiff1d(np.flatnonzero(CELL==cell),h));c=remaining[:ncal];t=remaining[ncal:]
        for p,v in zip(parts,(t,c,h)):p.extend(v.tolist())
    out=tuple(np.array(sorted(v)) for v in parts)
    assert len(set(np.concatenate(out)))==len(SCENES) and not set(out[2])&set(np.r_[old_cal,old_held])
    return out

def run(replication=False):
    train,cal,held=replication_split() if replication else split();pairs=make_pairs(held,82959 if replication else 82933)
    seeds=(82121,82123,82139) if replication else SEEDS
    rows=[];models=[];probe_rows=[]
    for seed in seeds:
        for model in PROGRAMS+('random',):
            program='shape' if model=='random' else model
            p=initial(seed) if model=='random' else fit(seed,program,train)
            hidden=forward(p,X);prediction=(hidden[2]>0).astype(int);y=labels(program,R)
            acc={part:{str(c):[int((prediction[ids[CELL[ids]==c]]==y[ids[CELL[ids]==c]]).sum()),int((CELL[ids]==c).sum())] for c in range(4)} for part,ids in [('train',train),('cal',cal),('held',held)]}
            models.append(dict(seed=seed,model=model,program=program,accuracy=acc,weights_sha256=__import__('hashlib').sha256(b''.join(z.tobytes() for z in p)).hexdigest()))
            for layer,h in enumerate(hidden[:2]):
                for k in (0,1):
                    dirs,(center,w),ncal=directions(h,cal,k,seed+layer*100+k)
                    target=R[held,k];probe_pred=((h[held]-center)@w>0)
                    probe_rows.append(dict(seed=seed,model=model,layer=layer,concept=k,n=len(held),correct=int((target==probe_pred).sum()),
                                           balanced_correct=[int((probe_pred[target==bool(q)]==bool(q)).sum()) for q in (0,1)],
                                           balanced_n=[int((target==bool(q)).sum()) for q in (0,1)],matched_cal_pairs=ncal))
                    for mode,context in itertools.product(('toggle','sham'),('opposite','same')):
                        sub=[z[:3] for z in pairs if z[3:]==(k,mode,context)]
                        a,b,d=np.array(sub).T
                        semantic=R[a].copy();semantic[:,k]=R[d,k];oracle=labels(program,semantic)
                        if not np.array_equal(oracle,y[b]):raise ValueError('semantic oracle mismatch')
                        natural=prediction[b];eligible=(prediction[a]==y[a])&(natural==oracle);active=oracle!=y[a]
                        base=h[a];donor=h[d]
                        if not np.array_equal((suffix(p,layer,base)>0).astype(int),prediction[a]):raise ValueError('suffix mismatch')
                        ps={'no_edit':prediction[a],'whole_donor':prediction[d]}
                        amplitudes={name:(donor-base)@u for name,u in dirs.items()}
                        for name,u in dirs.items():
                            patched=base+amplitudes[name][:,None]*u
                            ps[name]=(suffix(p,layer,patched)>0).astype(int)
                        # Diagnostic controls added after the first pilot, not selected by labels.
                        for name,direction,budget in [('probe_matched_energy','probe','matched_difference'),('matched_probe_energy','matched_difference','probe'),('random_matched_energy','random_rank1','matched_difference')]:
                            u=dirs[direction];amp=np.sign(amplitudes[direction])*np.abs(amplitudes[budget])
                            patched=base+amp[:,None]*u
                            ps[name]=(suffix(p,layer,patched)>0).astype(int)
                        energy={name:float(np.mean(amp*amp)) for name,amp in amplitudes.items()}
                        rows.append(dict(seed=seed,model=model,program=program,layer=layer,concept=k,mode=mode,context=context,natural_oracle_correct=int((natural==oracle).sum()),mean_squared_projection=energy,results={name:metric(pred,oracle,natural,eligible,active) for name,pred in ps.items()}))
    return dict(protocol='semantic-relational-twins-v1',numpy=np.__version__,seeds=seeds,train_indices=train.tolist(),cal_indices=cal.tolist(),held_indices=held.tolist(),pairs=pairs,models=models,probes=probe_rows,rows=rows)

def main():
    arg=argparse.ArgumentParser();arg.add_argument('--verify-repeat',action='store_true');arg.add_argument('--replication',action='store_true');a=arg.parse_args()
    r=run(a.replication)
    if a.verify_repeat and r!=run(a.replication):raise ValueError('repeat mismatch')
    print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main()
