# Next experiment: prospective causal recovery with a noninferiority gate

The reduced GPT-2 IOI pilot is closed. Do not tune doses, layers, penalties,
or subgroup choices on either public-test prefix already read ([0,10) smoke,
[10,30) pilot). Keep this prior outcome even if later tests differ.

Before a new run, commit fresh split manifests and verify exact base-prompt
deduplication across training, calibration, and held data. Suggested bounded
IOI design: official train rows [36,164) for fit and [164,292) for calibration;
reserve official public test rows [30,286) for final assessment. Remove any
prompt overlap using a score-blind deterministic rule, and cluster all
interventions of a base prompt. If hardware can support it, fix seeds
585, 314, 2718, 2026 before starting and block by seed so that arms share
initialization within each seed. Train the original official DAS unchanged.
Keep comparator rank, heads, budget, eligible rows, and FP32 hooks matched.

Use a different method: minimize centered non-name nuisance subject to a
predeclared target noninferiority budget via a projected dual-ascent update on
training only. Begin with initialization from the matched DAS checkpoint;
allow the control the same extra optimizer steps and batch order with its
target-only loss. Lock dual initialization, candidate schedule, constraints
and total updates in a protocol commit before observing fresh calibration.
No tuning from the closed study or from the held partition.

Calibration promotion requires both a one-sided 95% paired cluster upper
confidence bound on relative official target MSE degradation ≤5%, and an
upper confidence bound on absolute nuisance change <0. Resample base prompts
with all conditions and seeds together and apply a predeclared multiplicity
correction if comparing multiple candidates. Publish calibration, including
all failed candidates. Do not load held rows if nothing qualifies. If a
candidate qualifies, freeze the pipeline/checkpoints and evaluate once; use
the same target/noninferiority and nuisance criteria to determine whether
the held data support a win. Always publish per-condition estimates and
all effect intervals, without claiming effects outside the tested design.
Before paying for or launching an extended run, profile one bounded shard;
use Colab/accelerator if feasible rather than an unbounded CPU run.

Independent extension: after validating parity with the official
[RAVEL benchmark](https://github.com/explanare/ravel) on its own dataset and
model pins, use official entity/template partitions and report its separate
cause and isolation scores. Compare matched-rank DAS and MDAS under the
official evaluator and treat MDAS as a strong candidate baseline, not a
proxy from the IOI vocabulary metric. A frontier claim requires independent
tasks, meaningful matched gains, and uncertainty that rules out the
prespecified null/tradeoff, not an isolated condition.
