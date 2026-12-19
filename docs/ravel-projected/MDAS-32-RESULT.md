# Native MDAS32: train completed, fixed validation scorer staged

The fixed 32-update BF16 CPU fit completed exit 0 without loading or
scoring validation files. The two-example seen Country training probe
cross-entropy was:

| Update | 0 | 1 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CE | 4.288064 | 4.271148 | 4.234586 | 4.223054 | 4.195241 | 4.123499 | 4.074157 | 4.048606 |

This is a 5.58% relative fit-probe decrease, not causal accuracy. The last
eight updates improved the probe by 0.02555 nat. CPU optimizer-step time
was 217.754 s total, median 6.709 s; fitting plus probes/checkpoints cost
244.602 s (shared model initialization and prior-fit diagnosis excluded).
The final checkpoint SHA-256 is
`be4ba8164eb8d6b0db67b144a3ff9a9b10d8c45d7f3592ebda403e31e5f7310e`.
It was read with weights-only load and verified against the exact manifest,
optimizer step 32 and Torch RNG payload. Replay produces this exact trained
intervention without publishing checkpoint weights.

The locked separate fixed-checkpoint read uses only the 12 previously
reserved public entity-val pairs, not a tuning set or private/public
test. Official scorer measures the same generated suffix under original
(no-op) and edited models. Country compares to donor target; Language
and Continent compare to base target. Report per-case IDs and paired
incorrect-to-correct/correct-to-incorrect/suffix-change counts; no
selection or further calibration.

[Exact train trace](receipts/mdas32-fit.json) · [Reserved val](receipts/mdas32-val-reservation.json).
