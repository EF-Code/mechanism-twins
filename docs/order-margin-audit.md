# Direct calibration of FP16 order errors

Mechanism Twins orders subject-level patch effects within an adjective pair.
The previous screen used twice the largest single-effect calibration error:
a conservative way to turn the observed endpoint error into an order
threshold. An alternative calibrates the error of the comparison itself.
For one calibration adjective column, with signed error `e_i` at each
subject, the largest observed pair-gap error is `max(e_i) - min(e_i)`.
Take the maximum over calibration columns. A common error shared by all
subjects in a column then cancels rather than paying for it twice.

Both rules are empirical screens, not certified bounds. The experiment uses
the same prior calibration grid for both rules, at each checkpoint and
boundary, and reports only decisions with magnitude strictly above the
threshold. The new frozen BERT-Tiny forward pass uses 12 new nouns, eight
new adjective pairs, and two templates (192 patch slots and 1,056 pairwise
decisions). The close-gap diagnostic picks the three closest comparisons
per adjective and template **using FP16 observations only**; FP32 is only
used to judge the results. Decisions share patch effects and the two
templates share vocabulary, so these are not independent observations.

| FP16 activation storage; readout | Accepted, endpoint → gap | Accepted disagreements | Unique FP32 replay slots, endpoint → gap |
|---|---:|---:|---:|
| Store completed effect in FP16 | 1,024 → 1,029 | 0 → 0 | 55 → 47 |
| Keep FP32 readout | 1,025 → 1,032 | 0 → 0 | 54 → 42 |
| Round logits separately | 175 → 242 | 3 → 3 | 187 → 186 |
| Round contrasts separately | 141 → 299 | 0 → 0 | 190 → 186 |

For the paired FP16 effect, the 48 designated close comparisons accepted
21 → 24, with zero observed disagreements. The replay count deduplicates
endpoints within each template and counts templates separately; it is a
simulation using reference readouts, not a latency or GPU measurement.
On the published grids, paired-effect acceptance grew from 231 to 232
on Tiny and 475 to 476 on Base, with no accepted disagreements. However,
on the historical Tiny grid the tighter raw-logit screen accepted one
wrong order the endpoint screen would have replayed. Keep thresholds local
to the checkpoint, patch boundary, and readout layout. Do not apply the
tighter rule to separately rounded endpoints as a general default.

Reproduce with the pinned BERT-Tiny assets used in the
[FP16 readout audit](fp16-readout-audit.md):

```sh
OPENBLAS_NUM_THREADS=2 python order_margin_audit.py --checkpoint /path/to/bert-tiny-assets --out /tmp/order_margin_audit.json
```

The [complete receipt](../results/order_margin_audit.json.gz) includes new
FP32 and FP16 effects, calibration thresholds, historical artifact hashes,
and outcomes for all comparisons and the close-gap subset. No weights
were changed.
