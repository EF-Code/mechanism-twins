# Source-coordinate transport at matched displacement

A second prospectively locked Base cohort contains 96 ordered edits (8 nouns × 6 adjective pairs × 2 directions), lexically disjoint from original fitting, calibration, and all prior held cohorts. The intervention now reads paired source and recipient activations and transports six donor-difference coordinates, rather than choosing one fixed direction. Controls include a direct rank-6 donor-difference projection and an equally sized 36-coefficient target-only map. The collateral-sensitive map fits the same data and parameterization; only the calibration FP32 finite-difference penalty differs. All active arms match per-example residual norm to the previously calibrated 8× scalar. Full FP32 donor is a privileged reference, not the projection control. Primary: mean per-row target-margin absolute error + 2× unrelated-vocabulary drift RMS against untouched FP32. 5,000 crossed resamples retain reciprocal edits in each noun/pair cell.

| Arm | Full donor flips recovered | Extra flips on 55 reference negatives | Margin MAE | Collateral pooled RMS | Joint score |
|---|---:|---:|---:|---:|---:|
| Scalar linear, matched | 13/41 | 0 | 3.361 | 0.789 | 4.803 |
| Direct rank-6 projection | 11/41 | 0 | 3.350 | 0.765 | 4.684 |
| Target-only rank-6 | 5/41 | 1 | 4.331 | 0.719 | 5.556 |
| Collateral-sensitive rank-6 | 8/41 | 0 | 3.920 | 0.659 | 5.082 |

Penalized minus target-only joint difference −0.474 [−0.918,−0.140]. This establishes a local gain against the matched regression, but not against direct projection (+0.398 [0.210,0.654]) or scalar linear (+0.279 [0.023,0.587]). The penalized variant trades target fidelity for lower drift against these stronger controls. Geometry used only 18 calibration rows for a 36-coefficient map with ridge; independent tasks/architectures are untested. No DAS/MDAS comparison or frontier claim.

Use the pinned Base and vocabulary downloads in the prior frozen-polarity report and run `OPENBLAS_NUM_THREADS=4 python source_coordinate_transport.py`. Both scripts and per-case receipts are on this branch. A useful external continuation is RAVEL's official TinyLlama setup, preserving entity/template splits and testing cause and isolation with its official DAS/MDAS comparator under an explicit reduced budget.
