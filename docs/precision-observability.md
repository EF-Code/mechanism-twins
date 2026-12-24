# Precision-aware observability: erasure is not the same as uncertainty

A follow-up to the [independent CNN precision-floor experiment](frozen-cnn-floor.md), using the same two public trained CNN and MLP checkpoints without training or modifying them. The question is whether Mechanism Twins can identify *where* a reference contrast ceases to be observable and calibrate a remaining measurement without conflating erased information with uncertainty. The [predeclared protocol](precision-observability-protocol.md) fixed the architectures, image cohorts, transformations, storage factorial, calibration rules and outcomes before the new held measurements. A reusable local decision/calibration module is included in [`observability.py`](../observability.py).

## 1. A boundary-relative observability statement

Let a frozen deterministic numerical computation factor at a complete stored/consumed boundary as `F(x) = H(T(x))`, with the same suffix, parameters, computation order and context for the two observations. If the actual stored tensors `T(x)` and `T(x')` are bitwise identical, then `H(T(x)) = H(T(x'))`. No deterministic computation from those tensors alone can distinguish that pair. This is an equality proof about that observed boundary, not an assertion that the original observations were equal or that a higher-precision reference has no effect. If only a single coordinate, margin or a lossy summary matches, the argument does not apply.

We propose a three-way diagnostic: **erased** at a verified complete boundary; **resolved** in sign under an independently calibrated paired-error interval; or **indeterminate**. An erased observation can still have a nonzero high-precision contrast. An indeterminate result is not proof of no effect.

## 2. Exact directional rounding fixture

For the CNN's source preprocessing, write `x = p/255`, where `p` is one of the 256 unsigned eight-bit pixel values. Let `q` be the nearest nonnegative binary16 value and `q-`, `q+` its immediate neighbors. For `x>0`, the nearest lower/upper boundaries occur at midpoints `(q+q-)/2` and `(q+q+)/2`. Under a proportional darkening, the first candidate relative breakpoint is `1 - midpoint_lower/x`; for unclipped brightening it is `midpoint_upper/x - 1`. At the midpoint, ties-to-even determines whether the stored value changes. Saturation at 0 and 1 is handled separately. Enumerating exact rational binary16 neighbors over this **entire finite input alphabet** yields:

| Direction | First breakpoint (fraction of input scale) | Percentage | Levels that cross at the exact first tie |
|---|---:|---:|---:|
| Darkening | 1/65,536 | 0.00152587890625% | 10 |
| Brightening (clipped) | 1/978,944 | 0.000102151% | 1 (239) |

The first brightening breakpoint is about 14.94 times smaller. At equal-magnitude 0.001% changes, zero pixel levels change under darkening while three (175, 207, 239) change under brightening. The prespecified darkening bracket changes 0 levels below the first breakpoint, 10 at it and 20 above it. The exact rational results and actual binary64 preprocessing followed by binary16 cast agreed for all ten declared transformations. This is a directional statement about the given preprocessing and discrete alphabet; not a universal neural network sensitivity limit.

## 3. Where information disappears

A full storage factorial (F16/F32 input, weights/biases, hidden activation storage, fixed F32 arithmetic) on two models and 1,024 new images gave 640 architecture/cohort/regime/transformation rows. Every previous frozen-model image index (3,584) was excluded. Each of four cohorts has 128 calibration and 128 held images; all conditions share image IDs. Eight independent parity checks matched our previous forward implementations exactly, and all 31,616 observed erased cases across calibration and held partitions satisfied the deterministic suffix invariant (bitwise identical downstream consumed tensors and logits).

For all-F16 storage, the earliest exact equality counts in 512 held examples were:

| Checkpoint / transformation | Input | Hidden-boundary 1 | Hidden-boundary 2 | All erased | Survivors |
|---|---:|---:|---:|---:|---:|
| CNN, 0.001% darker | 512 | 0 | 0 | 512 | 0 |
| CNN, 0.001% brighter | 210 | 0 | 0 | 210 | 302 |
| CNN, at darkening breakpoint | 45 | 2 | 10 | 57 | 455 |
| MLP, 0.001% darker | 67 | 35 | 24 | 126 | 386 |
| MLP, 0.001% brighter | 85 | 45 | 11 | 141 | 371 |

Every erased observation in these non-sham rows had a nonzero F64 reference contrast. The first hidden/dense-consumed tensors are actual stored arrays, not layer summaries. The CNN's zero darkening sensitivity is fully explained by input aliasing at the weakest dose. In the MLP, a changed input can survive the first cast and still be erased downstream; its normalization differs from the CNN's. Even with a distinct complete input, the whole downstream observed state can subsequently become indistinguishable. Equality of the stored state does not imply that upstream semantics or a learned circuit has been identified.

Across all nine non-sham conditions and eight regimes, CNN erasure occurred on 5,488 input comparisons and 83 further downstream comparisons out of 36,864 held model/condition/image instances. In the MLP, 984 input and 983 downstream cases were erased out of 36,864. These counts summarize dependent factorial observations, not 36,864 independent images.

### A measurement intervention: distinguish parameter from dynamic storage

For the weakest darkening condition, the following rows use the survivor-conditioned paired threshold of Section 4. The number of correctly resolved signs and the number of wrong or reference-zero signs are both reported; an erased example cannot be resolved.

| Input / weights / hidden storage | CNN erased | CNN correct / wrong | MLP erased | MLP correct / wrong |
|---|---:|---:|---:|---:|
| F16 / F16 / F16 | 512 | 0 / 0 | 126 | 13 / 8 |
| F32 / F16 / F16 | 2 | 17 / 3 | 58 | 30 / 0 |
| F32 / F16 / F32 | 0 | 512 / 0 | 0 | 511 / 0 |
| F32 / F32 / F32 | 0 | 512 / 0 | 0 | 511 / 0 |

The weight-only change cannot recover inputs erased before inference. Preserving the input alone removes input erasure but may leave an effect erased or noisy at hidden storage. In these two networks, preserving both the input and hidden storage while retaining F16 weight storage restored essentially the same measured weak contrast as all-F32 storage. The mean absolute CNN paired reference error falls from 7.64e-4 with only input in F32 to 4.12e-6 with input and hidden storage in F32; for the MLP, from 3.77e-4 to 1.40e-6. This is a controlled *numerical measurement* result using simulated storage casts and fixed arithmetic, not a prescription for deploying mixed-precision models or evidence that preserving these tensors is sufficient for other architectures or larger models.

## 4. Conditional paired calibration after a structural gate

Let `S` mean that the two observations survive the exact-boundary equality gate, and define the residual `R = |Delta_low - Delta_ref|`. Within a declared architecture/precision/transformation condition, fit a radius from independent calibration **survivors**, using the `ceil((m+1)(1-alpha))`-th residual order statistic for `m` surviving calibration pairs and alpha=0.05. If the rank exceeds `m`, use infinity (abstain). Construct `Delta_low ± radius` only for survivors. Resolve the sign only if this interval excludes zero.

**Guarantee, under the stated assumptions.** If the pairs are exchangeable, the survival predicate is fixed before fitting and the test pair is a survivor, then conditional on the number of calibration survivors, their residuals and that test-survivor residual are exchangeable. Permuting only members of the survivor stratum does not change the joint distribution. The test residual's conservative rank thus gives a marginal interval miss probability at most alpha for a new survivor of that matching condition. Ties and the floor are conservative; insufficient calibration makes the bound uninformative. A wrong resolved sign (against an exactly nonzero reference sign) implies an interval miss, so its *unconditional* probability among survivors is bounded under these assumptions. This does not guarantee the error fraction conditional on resolution, because resolution further selects observations. Nor does it give simultaneous coverage over architectures, doses or multiple measurement sites.

A simple counterexample shows why all-pair marginal calibration is not sufficient for this purpose. Suppose 97.5% of pairs are erased with zero residual and surviving pairs (2.5%) all have residual 10. The aggregate 95% bound can be nearly zero, giving zero coverage within the survivor stratum. The actual experiments are not that extreme, but matching the residual definition and the survival stratum are distinct requirements.

All results below pool nine non-sham conditions and eight precision configurations, with separate thresholds for each cohort/regime/condition. They are descriptive counts; the denominators share the same held images repeatedly. The older transferred threshold is a single-input calibration, not a paired-residual certificate. The all-pair matched threshold has an aggregate marginal interpretation, not necessarily within survivors.

| Architecture / calibration | Survivors | Interval misses | Resolved correct signs | Wrong/ref-zero signs | Indeterminate |
|---|---:|---:|---:|---:|---:|
| CNN, transferred single-input | 31,293 | 2,211 (7.07%) | 12,110 | 15 | 19,168 |
| CNN, matched paired all | 31,293 | 1,423 (4.55%) | 15,989 | 160 | 15,144 |
| CNN, matched paired survivor | 31,293 | 1,348 (4.31%) | 15,965 | 129 | 15,199 |
| MLP, transferred single-input | 34,897 | 976 (2.80%) | 12,939 | 0 | 21,958 |
| MLP, matched paired all | 34,897 | 1,612 (4.62%) | 16,657 | 125 | 18,115 |
| MLP, matched paired survivor | 34,897 | 1,497 (4.29%) | 16,562 | 106 | 18,229 |

Conditioning on survival reduces interval misses *and* wrong calls relative to pooled matched calibration in both models, with a small cost in correctly resolved calls (24 CNN, 95 MLP). Compared with the previous single-input rule, it resolves many more correct signs (3,855 CNN, 3,623 MLP), but also more wrong signs. On the MLP, the transferred rule is conservative, not categorically inferior. There is no universal dominance or guarantee that a prespecified 5% rule gives exactly 5% realized misses; do not mistake empirical coverage or fewer abstentions for mechanism identification. The identical-image sham is erased at input in every case with a deterministic fixed suffix, deliberately a trivial null. Thirty-two non-sham CNN calibration conditions had no survivors and assigned an unbounded threshold; no held survivors occurred in those conditions. The separate synthetic unit test covers a small-but-nonzero survivor stratum.

## 5. Reproduction and research scope

Requires Python 3.10+, NumPy 2.3.5 and ONNX 1.19.1. The earlier unchanged CNN experiment separately cross-checked ONNX Runtime CPU, while this follow-up uses a pinned NumPy numerical implementation for all comparisons. All parameters and input digests are checked before running, images are not saved to the repository, and all transforms are untargeted brightness shifts on ordinary test images. The full audited results are in [`results/precision_observability.json.gz`](../results/precision_observability.json.gz).

```sh
python -m pip install numpy==2.3.5 onnx==1.19.1
python precision_observability.py --self-test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python precision_observability.py --verify-repeat > precision-observability.json
python -m unittest -v
```

The full repeated run and independent invocation matched byte for byte. Tests cover exact binary16 midpoints, complete stored-tensor equality versus signed-zero bit identity, deterministic suffix invariant, matched survivor ranks, the calibration counterexample and three-way decisions that do not consult held reference values.

## Assessment and next gate

A candidate research contribution is this **boundary-conditioned observability** protocol: a structural erasure check followed by paired-error calibration on the applicable survivor population. It combines established deterministic equivalence, floating-point rounding and conformal ranking; novelty and usefulness beyond this controlled test are not established. We have evidence from two tiny frozen classifiers, not real accelerator kernels or learned mechanisms in a frontier model. A next gate must test the same protocol on a frozen transformer with accessible, actually consumed activation tensors, compare an independent runtime's precision semantics and a higher-precision reference, and freeze the observation family and calibration population before testing. No claim of improving model capability or identifying a circuit follows from the current results.
