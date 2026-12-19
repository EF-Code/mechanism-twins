# Matched collateral-sensitive DAS: held MIB GPT-2 IOI pilot

Both entry points completed on CPU. The [prospective protocol](MIB-IOI-COLLATERAL.md) and [calibration lock](collateral-receipts/cal-lock.json) predate held scoring. This is a reduced one-seed public pilot, not a reproduction of published full MIB or a leaderboard submission.

The four-condition fit produced position coefficient 2.136322 and token coefficient 0.684080 (in-sample R² 0.693659). Matched DAS trained on 54 eligible pair-cases (18 position, 17 token, 19 joint). The 30 calibration cases (10 per condition) gave the following case-weighted means:

| Weight | Official MSE | Centered non-name MSE | Decision |
|---:|---:|---:|:---|
| 0 | 1.952800 | 0.165038 | Matched official DAS |
| 0.25 | 1.848680 | 0.174882 | Ineligible: nuisance increased |
| 1 | 2.038903 | 0.163587 | Eligible: −0.88% nuisance, +4.41% target MSE |

Only λ=1 and the unchanged official target-only DAS advanced. Frozen eligibility checks admitted 52 of 60 pair-cases from 19 distinct held prompts across three conditions:

| Held condition | n | Official MSE: DAS → λ=1 | Centered non-name MSE: DAS → λ=1 |
|:---|---:|---:|---:|
| Position only | 17 | 2.547391 → 2.564081 | 0.212135 → 0.203440 |
| Token only | 17 | 1.801296 → 1.883109 | 0.263568 → 0.254970 |
| Joint | 18 | 2.108792 → 2.485003 | 0.041202 → 0.042739 |
| Pooled, case-weighted | 52 | 2.151652 → 2.314082 | 0.169780 → 0.164659 |

Paired changes (λ=1 minus DAS, 5,000 prompt-cluster percentile draws): official MSE +0.162430 [−0.079113, +0.409738]; centered non-name MSE −0.005121 [−0.010743, +0.000360]. The point estimates do not dominate official DAS. Official target MSE increased in all three conditions (+7.55% pooled), and nuisance moved up on the joint condition. The pooled nuisance reduction is inconclusive. Per-condition intervals are descriptive and not multiplicity-adjusted. The nuisance metric measures displacement, not preservation of downstream abilities.

[Per-case receipt](collateral-receipts/held.json) · [Paired summary](collateral-receipts/held-summary.json). No post-holdout re-selection.
