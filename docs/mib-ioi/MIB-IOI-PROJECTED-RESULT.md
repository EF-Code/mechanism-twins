# Projected causal-isolation gradient pilot: no promotion

Both upstream GPT-2 IOI entry points exited 0 in the clean two-thread CPU environment, following the [locked protocol](MIB-IOI-PROJECTED.md). The public-test slice [30,62) remained unopened: the only candidate failed both preregistered one-sided calibration bounds.

Matched fit used 51 eligible pairs (18/16/17). Calibration admitted 48 pair-cases clustered into 16 distinct prompts. We classified no-ops by whether the causal output-position variable equals its recipient value, not the upstream condition name. In this slice the joint source swap supplied the no-ops.

| Upstream calibration condition | Count | No-ops | Official DAS MSE | Projected MSE |
|---|---:|---:|---:|---:|
| s1_io_flip | 16 | 0 | 2.250526 | 2.279870 |
| s2_io_flip | 16 | 0 | 1.695140 | 1.671074 |
| s1_ioi_flip_s2_ioi_flip | 16 | 16 | 1.658676 | 1.618652 |
| Pooled active causal changes | 32 | 0 | 1.972833 | 1.975472 |

For the 16 true no-ops, mean squared movement in the official IO-minus-subject margin went from 0.363890 to 0.344923 (difference −0.018967). Bootstrap 95% two-sided intervals were [−11.18%, +14.92%] for relative active MSE and [−0.152400, +0.113799] for absolute isolation MSE change. One-sided upper bounds were +12.49% and +0.089762, failing the required ≤+5% and <0 respectively.

The operation was not silently inactive: the first logged mixed training batch (2 no-ops of 6) used projection correction −0.037286; the second (3 no-ops) had no gradient conflict and used 0. The candidate took 50.0 s for the matched two optimizer epochs versus 26.0 s for DAS, so there is no compute-neutral advantage implied. The comparison tests the bundled semantic-isolation objective plus gradient projection. It does not establish an effect of projection in isolation. A direct, rank-matched summed cause+isolation (MDAS-style) control is needed for that on a new task or fresh cohort.

[Exact calibration receipt](projected-receipts/cal-lock.json) · [Causal target fit](projected-receipts/four-condition-linear.json).
