"""Verify sequence-level and per-token parity vs native unbatched scorer."""
import json
import sys
from pathlib import Path
old,new = (json.loads(Path(x).read_text()) for x in sys.argv[1:])
assert old['manifest']==new['manifest'], 'Manifest mismatch'
logs_a,unbatched = old['result']
logs_b,batched = new['result']
assert logs_a==logs_b, 'Training trace mismatch'
cases=batched['cases']
out=batched['last_generation_batch']['all-val']
assert len(cases)==len(out['inv_outputs'])
for row,pred,y,b in zip(cases,out['inv_outputs'],out['inv_labels'],out['base_labels'],strict=True):
    exp=unbatched[row['stratum']]
    assert row['metrics']==exp['metrics'], row['stratum']
    assert (pred,y,b)==(exp['inv_outputs'][0],exp['inv_labels'][0],exp['base_labels'][0]), row['stratum']
print(f'Exact sequence, desired labels, and scorer parity on {len(cases)} DAS calibration rows')
