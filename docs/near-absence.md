# Detecting a near-miss candidate set

The [blinded discrimination benchmark](blind-discrimination.md) found that a small set of targeted patches could distinguish opposing mechanisms, but rarely detect an omitted mechanism near a listed one. This follow-up asks whether a test focused on the variation that separates the candidates can distinguish a close omission from measurement noise.

## Test and controls

Fix a candidate library and select active patches with the original acquisition rule. For each prefix of the resulting patch sequence, form a matrix whose columns are the six predicted response vectors. Compare three ways to reject the entire library:

1. **Chi-square residual:** Use the original test, which compares the minimum squared error against the full measurement-noise distribution.
2. **Conditional residual:** Use the same statistic, but simulate its null distribution separately for each candidate under the actual selected design.
3. **Conditional in-plane residual:** Project the measured response and candidates into the centered affine span of the candidate columns before taking the minimum squared error. The span is recovered from the anonymous prediction matrix alone. The score is also the reduction in squared error obtained by relaxing the restriction to a listed candidate and fitting an arbitrary vector in that affine span.

For each conditional test, simulate 399 independent Gaussian noise vectors and reuse them across candidate nulls. For each candidate, compute the add-one upper-tail Monte Carlo p-value, counting ties as exceedances. Reject only if the **maximum** of the six p-values is at most 0.05. Under any true listed candidate, its observed and simulated scores are exchangeable conditional on the design; the union-null rule is at least as conservative as testing that true candidate. This holds per fixed budget with independent Gaussian noise at the stated scale, not for choosing a stopping time after inspecting multiple p-values.

No family-specific fitting or parameter search is used. Two independent roots each generate 300 targets per family; they are disjoint from the prior benchmark. The held-out gated-interaction generator is never passed to the scoring function. Missing alternatives are independently placed on one of the two outer sides of a randomly anchored pair, at gaps of 0.09 and 0.60 radians from the nearest candidate. We keep patch acquisition and measurement noise fixed across compared methods. In addition to correctly specified listed targets, we test two kinds of misspecification at a true generating slot: measurement SD 35% above the assumed scale, and candidate prediction bias perpendicular to the candidate span at 0.12-logit RMS. Per-target simulations are evaluated at 4, 8, 16, 32 and 64 patches.

## Results

Gated-interaction family. Each pair gives the rates for roots 87001 and 91019. Brackets show paired 95% percentile bootstrap intervals over independent simulated targets in each root; these do not cover variation across mechanism families or make simultaneous claims.

| Patches | Near-miss rejection, chi-square | Conditional residual | Conditional in-plane | In-plane gain vs. chi-square (percentage points) | False rejection, in-plane |
|---:|---:|---:|---:|---:|---:|
| 4 | 9.3% / 8.0% | 10.3% / 8.3% | 10.3% / 14.3% | +1.0 [−1.7, 3.7] / +6.3 [2.3, 10.7] | 4.7% / 4.0% |
| 8 | 8.7% / 8.7% | 10.0% / 10.0% | 18.3% / 21.0% | +9.7 [5.3, 14.0] / +12.3 [8.0, 16.7] | 3.7% / 6.0% |
| 16 | 10.7% / 8.0% | 10.0% / 8.7% | 24.3% / 27.7% | +13.7 [8.3, 19.3] / +19.7 [14.3, 25.0] | 2.7% / 5.3% |
| 32 | 10.0% / 8.3% | 10.0% / 9.7% | 30.0% / 32.0% | +20.0 [14.7, 25.3] / +23.7 [17.7, 29.7] | 3.3% / 3.0% |
| 64 | 10.3% / 9.0% | 11.3% / 7.7% | 31.3% / 35.0% | +21.0 [14.7, 26.7] / +26.0 [20.3, 31.7] | 3.7% / 6.0% |

Calibration alone did not close the gap. Restricting the statistic to directions that separate the library increased detection, but most close omissions in the gated family survived even 64 patches. At 64 patches, in-plane detection was 78.3% / 79.3% for direct and 65.0% / 64.0% for context-modulated targets. Far omissions were detected in all gated-interaction targets by the in-plane test at 32 and 64 patches.

The controls distinguish specificity from robustness. At 32 patches on the gated family, an incorrect noise scale raised in-plane false rejection to 17.3% / 15.3%, even though the original statistic rose much further (79.0% / 79.0%). The constructed perpendicular bias left in-plane rejection unchanged, while the original statistic rejected 89.3% / 87.3%. Perpendicular mismatch is discarded by design: the same invariance would hide a genuinely missing mechanism if its evidence were entirely perpendicular. The test is therefore suitable for deviations resembling candidate variation, not as a general model-adequacy check.

This is a CPU simulation with known signature geometry and noise, not a training run or evidence of transformer mechanism recovery. A useful next experiment would estimate noise from repeated patches and allocate patches to separate a candidate from a continuous alternative, rather than optimize only separation among the listed candidates.

The [sham-noise follow-up](noise-calibration.md) checks calibration while keeping the identifying budget fixed at 32.

## Reproduce

Run from the repository root with Python and NumPy:

```sh
python -m unittest -v test_blind_discrimination test_near_absence
OPENBLAS_NUM_THREADS=1 python near_absence.py --root 87001 --output results/near_absence_87001.json
OPENBLAS_NUM_THREADS=1 python near_absence.py --root 91019 --output results/near_absence_91019.json
```

Full reports: [87001](../results/near_absence_87001.json), [91019](../results/near_absence_91019.json).
