# Calibrated-site polarity replication

The code, site menu, controls and 160 held cases per model (10 nouns × 8 adjective pairs × 2 reciprocal edits) were committed before scoring. Sites were selected by donor flip counts on a separate calibration grid (6 × 6 × 2), with independent original fitting prompts. Both model checkpoints and the shared vocabulary were hashed. Both learned arms use the same chosen host site, scalar encoder, interface coefficient counts and fit split; the norm-matched control also uses the same held displacement sizes, by design. Shuffled and fixed-sign controls preserve each case's displacement norm and are diagnostics, not independent predictions.

| Model | Calibrated site | FP32 donor flips / all items | Shared and norm-matched linear recovered | Shared and matched linear extra flips |
|---|---|---:|---:|---:|
| Tiny | Mask token | 68/160 | 2/68 | 3/92 |
| Base | Adjective token | 121/160 | 18/121 | 0/39 |

The two learned arms made identical flip decisions within each model. They agree with the FP32 flip decision on 91/160 (Tiny) and 57/160 (Base), including all FP32 negative cases. Shared-minus-matched-linear flip-rate differences are 0 percentage points on both positive-only and all-case analyses; crossed-bootstrap empirical intervals [0, 0] reflect exact agreement in this sample, not a population equivalence claim. Seeded crossed bootstrap resamples noun and adjective-pair clusters separately and keeps reciprocal rows together. All-case agreement intervals were calculated after this run, from the unmodified locked per-item margins. Tiny collateral drift relative to FP32 donor increased versus no edit (0.447 vs 0.409 RMS); Base drift fell (0.729 vs 0.873 RMS). The shared nonlinear transform shows no practically meaningful advantage over dose-matched linear in this cohort.

Run the parent experiment's download commands for the pinned files, then:
```sh
OPENBLAS_NUM_THREADS=4 python calibrated_polarity_bridge.py --tiny tiny.safetensors --base base.safetensors --vocab vocab.txt --output result.json
```
The result JSON contains every row and per-arm candidate margin, the calibrated-site counts, and paired confidence intervals.
