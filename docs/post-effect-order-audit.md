# Replay only when final FP16 effects tie

The earlier runtime audit used a calibrated gap to decide which pairs of
completed patch effects to replay. A single cast of the finished effect
doesn't need an empirical gap. IEEE round-to-nearest is monotone: if
`round(x) < round(y)`, then `x < y`, since `x >= y` would instead imply
`round(x) >= round(y)`. So any two *different* finite stored values have
the right strict order. Replay equal bins, including signed zeros.
Reject non-finite or overflowing caches; do not silently rank them.
This guarantees ordering, not accuracy of the stored effect magnitudes.

The key condition is that both stored results come from the same scalar
rounding function applied to the completed reference effect, with no
earlier lossy step. Rounding activations before running the model is not
that operation. Nor is rounding active and baseline logits separately.

## Shift audit

We compared 16 unseen nouns and 12 unseen adjective pairs across three new
syntactic templates on the same frozen BERT-Tiny checkpoint and patch site.
The gap was calibrated at each dose using the old calibration prompts.
Each dose has 576 distinct slots and 4,320 dependent within-column orders.

| Dose | Calibrated gap: replay slots | Equal bins only: replay slots | Wrong accepted, final cast | Wrong accepted, early activation cast + final cast |
|---|---:|---:|---:|---:|
| 1 | 108 | 10 | 0 | 7 |
| 1/16 | 132 | 28 | 0 | 170 |
| 1/64 | 168 | 63 | 0 | 584 |

The calibrated final-cast gate also made no ranking mistakes. Equal-bin
replay removed 98–105 slot recomputations versus that gate. The early-cast
counterexample rules out extending the result to approximate upstream
computation. This test did not time the two gates, and it does not change
the recommendation to prefer a plain FP32 effect cache if it fits.

```sh
OPENBLAS_NUM_THREADS=1 python post_effect_order_audit.py \
  --checkpoint /path/to/bert-tiny-assets --out /tmp/post-effect.json
```

[Compressed receipt](../results/post_effect_order_audit.json.gz)
