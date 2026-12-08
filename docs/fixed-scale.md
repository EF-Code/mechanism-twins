# Fixed-scale intervention audit

The [periodic-kernel comparison](periodic-kernel.md) matched each pair of interventions to the smaller of the two proposed magnitudes. This follow-up fixes the magnitude using only fit-token activations. It asks whether the predicted directions still differ when neither predictor determines the other's scale.

## Protocol

Twelve new one-block, two-head transformers were fit on full modular-addition grids at moduli 23 and 31, with root seeds 1877 and 2411. The Fourier and rank-four periodic-kernel predictors use the same fit identities, validation identities and twelve-candidate search grids as in v0.9, applied to new splits. Both the original and shifted identities of the edited operand are excluded from fitting and selection for that position. The other operand is swept over its full range. The holdout tests activation prediction, not arithmetic training generalization.

For each operand position, signed shift and key/value block separately, set the reference norm to the median norm of fit-identity displacements. The rule falls back to the pooled fit-pair median if fewer than three such transitions are available; that fallback was never needed. Apply 25%, 50% (the primary comparison), and 100% of that reference to each predicted direction. Near-zero proposal blocks remain zero rather than being normalized, so achieved norms need not be identical in aggregate. Report achieved norms alongside directions. In the primary offset group, mean reference-dose key/value norms were 10.45/12.30 for Fourier and 10.33/12.25 for the kernel. At native scale they were 4.49/6.19 and 0.68/0.65.

Use seeded random directions, sign-reversed learned directions at 50%, and actual donor directions with the same norm prescription. The last arm reads held activations only as a diagnostic, not as a predictive baseline. Full donor replay remains the positive control. Both fitted methods use no held donor data to fit, choose, or scale their proposals; their alignment with actual donor displacements is measured only for evaluation.

## Results

Primary offsets (±1, ±3 and ±5): 10,720 probes. Secondary offsets (±2 and ±4): 5,914 probes on the same models and splits. The table reports pooled rates; claims of consistency use the trained checkpoint as the unit.

| Edit | Primary exact shift | Primary mean circular error | Secondary exact shift |
|---|---:|---:|---:|
| Unchanged | 0.16% | 3.031 | 0.03% |
| Full donor replay | 97.80% | 0.143 | 97.21% |
| Fourier, native | 4.69% | 4.850 | 7.30% |
| Kernel, native | 0.22% | 3.146 | 1.25% |
| Fourier, 25% | 1.50% | 4.057 | 2.32% |
| Kernel, 25% | 0.94% | 3.989 | 1.25% |
| Fourier, 50% | 4.16% | 5.501 | 6.24% |
| Kernel, 50% | 2.31% | 5.466 | 3.08% |
| Random directions, 50% | 1.74% | 4.918 | 1.98% |
| Actual donor directions, 50% | 21.75% | 4.899 | 23.96% |
| Fourier, 100% | 4.70% | 6.397 | 5.70% |
| Kernel, 100% | 3.22% | 6.443 | 3.13% |
| Actual donor directions, 100% | 76.09% | 1.729 | 75.68% |

At 50%, Fourier produced more exact primary shifts in ten of twelve fits but lower mean error in only four. Each root cohort favored Fourier on exact shifts; the mean-error ranking reversed between cohorts. For the nine perfect-grid fits separately, Fourier reached 369/8,168 exact (4.52%) versus 185/8,168 (2.26%) and again had higher mean error (5.264 versus 5.240). Full replay reproduced direct donor logits within 0.000113 even on the three imperfect models.

The primary mean cosine with held donor displacement was 0.102 (keys) and 0.121 (values) for Fourier, versus 0.024 and −0.025 for the kernel. Reversing Fourier directions at the same 50% dose reduced exact hits from 446 to 251. Those are signs of directional information, not a reliable intervention. At full fixed dose the actual donor direction still reached 76.09%, while Fourier reached 4.70% and random directions reached 3.14%. Thus a common magnitude alone cannot explain the gap. The donor direction is privileged, not a deployable solution, and the experiment does not identify which hidden coordinates or attention heads account for the gap.

## Decision

Close this comparison without another confirmatory sweep. No predictive edit improved both exact shifts and mean circular error consistently across the cohorts. Full replay confirms that the architecture can express the counterfactual; a four-dimensional fitted direction does not recover that behavior on held operand identities. This does not rule out richer fitted representations or a different model family. See the [research log](research-log.md#synthesis) for what the complete series supports.

## Reproduction

Run the [CPU notebook](../notebooks/fixed_scale.ipynb) or execute:

```sh
python fixed_scale.py --seed 1877 --output fixed-1877.json
python fixed_scale.py --seed 2411 --output fixed-2411.json
```

[Summary data](../results/fixed_scale_summary.json) · [Colab run records](../results/fixed_scale_colab.json.gz)
