# Original RAVEL TinyLlama: three-arm feasibility result

All three public-validation arms completed through real BF16 TinyLlama forward,
optimizer and original [RAVEL](https://github.com/explanare/ravel/tree/e421fc9e132b3613b1d0020f856d539217fb30ca) generation/scoring on one CPU thread. This is a rank-8,
layer-14, **one optimizer step** plumbing test. The current six validation
input pairs have zero digest overlap with the 12 earlier context-test smoke
pairs, and no test examples were scored in this experiment.

| Arm | Cause (Country changed to source) | Isolation (Language/Continent stayed at base) |
|---|---:|---:|
| Reduced DAS | 0/2 | 4/4 |
| Reduced MDAS | 0/2 | 4/4 |
| Projected reduced MDAS | 0/2 | 4/4 |

The two cause cases are one context-validation and one entity-validation
case; the four isolation cases are two attributes on both validation axes.
All six generated strings were identical among arms. This does not show
meaningful isolation while achieving cause and does not support any method
gain. The projected objective was live, with first-step opposing-gradient
correction −0.009751466; deterministic gradient tests separately covered
opposing and aligned cases.

The batched runner uses the original generation and metrics with one
frozen-order batch of six. Against the original scorer's six separately
generated DAS cases, the audit verified exact matches on generated three-token
sequences, both target label strings, per-case sequence/token metrics, and
training trace. All methods then used the same batched scoring.

To reproduce parity using the immutable receipts:

```sh
python verify_ravel_parity.py receipts/unbatched-das.json receipts/batched-das.json
```

The next discriminating run should verify a nonzero Country cause rate for
matched MDAS on a distinct, adequately sized calibration split before adding
held evaluation. Predeclare rank/updates, exact entity/context strata and
prompt-cluster confidence bounds; use a matched summed-objective MDAS control
and hold out fresh official test prompts not in either smoke. Do not promote
on this six-case feasibility check. Prefer a bounded accelerator run for
comparative fit; this CPU run tests plumbing, not a trained operating point.
