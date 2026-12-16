# FP16 storage at the blinded mechanism decision boundary

The [scalar effect order result](post-effect-order-audit.md) does not extend
to residual sums of squares computed from rounded effects. The test suite
includes a two-observation example with three distinct stored values in
each observation (two predictions and the measurement). Rounding all inputs
reverses the winner without a tie: the FP32 losses are about 10.54 and 9.16
millionths; scoring widened FP16 inputs gives about 8.11 and 10.73 millionths.

## Paired experiment

We held the acquired patch indices and observations fixed in the existing
[synthetic blinded fixture](blind-discrimination.md). Two independent roots,
300 targets per family per root, three families, three budgets, and listed,
near-absent, and far-absent targets give 16,200 decision cases from 1,800
independent synthetic trials. Cases within a trial share patches and noise.
We compare the exact FP32 argmin (not the benchmark's tolerance-based
fractional tie credit) and the existing chi-square reject decision.

In the early arm, candidate and observed effects are stored as FP16 and
widened before FP32 scoring. In the late arm, completed FP32 scores are
stored as FP16. A unique rounded minimum identifies the exact winner:
the same monotone cast cannot put a larger exact value strictly below a
smaller one. Re-evaluate ties for the minimum. For rejection, compare with
the rounded cutoff and re-evaluate on equality; the cutoff is the first
nonnegative FP32 loss rejected by the original test at that budget.
Nonfinite cached values do not certify decisions. Neither rule recovers
exact loss magnitudes or preserves arbitrary calculations performed on them.

| Patch budget | Cases | Early: changed winner | Early: changed reject decision | Late: replay either decision | Late: wrong accepted decision |
|---|---:|---:|---:|---:|---:|
| 4 | 5,400 | 1 | 1 | 0 | 0 |
| 16 | 5,400 | 3 | 2 | 6 | 0 |
| 32 | 5,400 | 4 | 3 | 8 | 0 |
| Total | 16,200 | 8 | 6 | 14 | 0 |

Keep FP32 through subtraction and score accumulation. A final-score cache
with replay is an option if an application needs only the decision; this
audit neither times it nor establishes a gain on a trained transformer.

```sh
OPENBLAS_NUM_THREADS=1 python mechanism_score_audit.py --out /tmp/score-audit.json
python -m unittest -v test_mechanism_score_audit
```

[Machine-readable receipt](../results/mechanism_score_audit.json).
