# Public MIB GPT-2 IOI: projected causal-isolation gradients

This reduced, single-seed pilot uses the pinned official public benchmark assets
and optimizer from the [baseline recipe](MIB-IOI-PREFLIGHT.md), not private data.
It tests semantic causal specificity, not a general vocabulary displacement metric.

- Fit: official train rows [36,60). Calibrate: official train rows [60,80).
  Assess: official public test rows [30,62), only after successful calibration.
  Abort on exact base-prompt overlap. Previously scored rows are not reused.
- Four official heads, shared batch order and initialization, seed 585, rank 32
  per head, two epochs, batch 6, position interchange only. Original benchmark
  comparator uses its unchanged target-only DAS objective. Original FP32 model
  admits eligible pairs before fitting or scoring either arm.
- A position-no-op is defined by the donor's causal output-position value
  equaling the recipient's. Its isolation loss is the squared change in the
  official IO-minus-subject neural margin from the unedited recipient.
  For position-changing cases, use the official squared error against causal
  target margin. Neither leaf criterion ignores an inconvenient condition.
- Candidate is a single constrained-gradient intervention, not a sweep.
  Let g_c be the gradient of the official cause loss on active cases, and
  g_i the isolation gradient on no-ops. When their inner product is negative,
  subtract its g_c-parallel component from g_i before summing. Otherwise
  use both as-is. This preserves the first-order target descent component
  before AdamW scaling, not a global noninferiority guarantee.
- A single one-sided 95% paired prompt-cluster bootstrap gate (5,000 draws,
  seed 585) requires an upper bound no greater than +5% relative active
  official MSE and strictly below zero absolute no-op isolation change.
  Publish both endpoints even on failure. Only a passing candidate may
  open the fresh held split. The small CPU pilot cannot establish general
  significance, and IOI isolation is not the independent RAVEL benchmark.

Use the pinned MIB repository's causal-variable directory as `MIB`,
plus `MODEL`, `DATA`, and a fresh `OUT` as absolute paths. Then run
`bash replay-ioi-projected.sh` (or set `PYTHON` to the pinned interpreter).
The benchmark runner emits separate per-case rows for every admitted arm and
condition. No tuning from either target variable or intervention outcomes in
the held file is permitted.
