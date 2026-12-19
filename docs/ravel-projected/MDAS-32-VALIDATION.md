# Fixed MDAS32 reserved validation: no causal switch, one isolation loss

The one previously locked step-32 checkpoint (`be4ba816…310e`) was scored
once on the 12 previously reserved public RAVEL entity-validation pairs.
Pinned BF16 TinyLlama, original three-token greedy scorer, and matching
unedited generation from the same pipeline. Exit code 0. No public or
private test result, selection, extra margin rescore, or retraining.

| Endpoint | n | Unedited | MDAS32 | Incorrect → correct | Correct → incorrect | Greedy suffix changes |
|---|---:|---:|---:|---:|---:|---:|
| Country source cause | 4 | 0/4 | 0/4 | 0 | 0 | 0 |
| Language isolation | 4 | 4/4 | 3/4 | 0 | 1 | 2 |
| Continent isolation | 4 | 4/4 | 4/4 | 0 | 0 | 0 |
| Pooled isolation | 8 | 8/8 | 7/8 | 0 | 1 | 2 |

One Language suffix change affected only tokens outside the masked label;
the other lost the correct target. All Country greedy sequences were
unchanged. The 5.58% seen-train CE reduction therefore did not produce
any official causal success on these cases and coincided with one
isolation error. The sample is intentionally small; this is evidence about
the fixed baseline, not a general MDAS effect or a frontier claim.

Scorer wall time: 50.10 s, excluding checkpoint/model initialization and
file hashing. [Exact per-case IDs and scores](receipts/mdas32-reserved-score.json).
Replay the existing local final checkpoint, without publishing model weights:

```sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 150s python -uB score_mdas32_reserved.py --ravel "$RAVEL" --model "$BF16" \
  --entity "$PUBLIC/tinyllama_city_entity_test.json" \
  --positions "$PUBLIC/tinyllama_city_prompt_to_entity_position.json" \
  --reservation receipts/mdas32-val-reservation.json --checkpoint "$STEP32" \
  --out "$OUT/reserved-score.json"
```
