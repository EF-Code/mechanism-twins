# Base dose-transfer follow-up

On the original calibration prompts, one global deployable multiplier was selected by candidate-margin MAE from the fixed menu 1×, 2×, 4×, 8×; it selected 8× (the top of the menu). Then both checkpoints and code stayed fixed. The second holdout was committed before the run and shares no nouns or adjective identities with fit, calibration, or the first holdout. It has 6 nouns × 4 pairs × 2 reciprocal directions = 48 rows. No true-donor norms or labels enter the tested policy. The norm-matched linear control sees the same per-case displacement magnitudes as shared by design.

| Treatment | Flip recovery (FP32-positive) | Extra flips (FP32-negative) | All-case flip agreement | Target margin MAE | Unrelated RMS vs FP32 donor |
|---|---:|---:|---:|---:|---:|
| Original shared | 0/31 | 0/17 | 17/48 | 3.335 | 0.641 |
| Rescaled shared | 12/31 | 0/17 | 29/48 | 2.425 | 0.765 |
| Rescaled norm-matched linear | 12/31 | 0/17 | 29/48 | 2.425 | 0.765 |

Rescaling increased eligible recovery by 38.7 percentage points (paired crossed-bootstrap empirical 95% interval 17.8 to 55.6). All-case agreement increased by 25.0 points (6.25 to 43.75). Both amplified arms made exactly the same flip decisions [0,0 empirical interval for their paired difference; no population equivalence claim]. The gain came with higher unrelated-logit drift; against unedited FP32 the RMS rose from 0.130 to 0.710. This is a dose/side-effect trade-off, not evidence that nonlinear processing improved the edit.

Run `OPENBLAS_NUM_THREADS=4 python base_calibrated_scale.py` from a folder with the pinned BERT-Base checkpoint and vocabulary described in the parent report. The machine-readable receipt retains all 48 cases and margins.
