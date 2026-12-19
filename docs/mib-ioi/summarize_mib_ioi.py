"""Paired condition and clustered pilot summaries; NumPy only."""
import collections
import json
import sys

import numpy as np

with open(sys.argv[1]) as f:
    receipt=json.load(f)
base=receipt['rows']['0.0']
candidate=receipt['rows'][str(receipt['chosen'])]
assert list(base)==list(candidate)
clusters=collections.defaultdict(list)
rng=np.random.default_rng(585)
keys=('mse','nuisance')

def paired(conditions):
    clusters.clear()
    for c in conditions:
        for b,a in zip(base[c],candidate[c],strict=True):
            assert a['row']==b['row']
            clusters[a['row']].append([a[k]-b[k] for k in keys])
    sums=np.stack([np.sum(x,axis=0) for x in clusters.values()])
    counts=np.array([len(x) for x in clusters.values()])
    draws=rng.integers(len(counts),size=(5000,len(counts)))
    diffs=sums[draws].sum(axis=1)/counts[draws].sum(axis=1)[:,None]
    return {
        'n_cases':int(counts.sum()),'n_prompts':len(counts),
        **{
            k:{'target_only':float(np.mean([r[k] for c in conditions for r in base[c]])),
               'penalized':float(np.mean([r[k] for c in conditions for r in candidate[c]])),
               'paired_change':float(sums[:,i].sum()/counts.sum()),
               'prompt_cluster_percentile_95':np.percentile(diffs[:,i],[2.5,97.5]).tolist()}
            for i,k in enumerate(keys)
        }
    }

print(json.dumps({'all':paired(list(base)),**{c:paired([c]) for c in base}},indent=2))
