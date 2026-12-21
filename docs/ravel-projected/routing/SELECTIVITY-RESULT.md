# Layer-14 nuisance projection: measurable direction effect, insufficient selectivity

The [locked diagnostic](SELECTIVITY-PROTOCOL.md) evaluated 42 previously scored TinyLlama FP32 RAVEL train-file calibration pairs, using three recipient-format folds. The experiment took 188 seconds. Both the 28-row reserve and the canonical evaluation files remain unopened for scoring.

| Intervention | Country donor answer / 12 | Other recipient answer / 30 | Other donor answer / 30 |
| --- | ---: | ---: | ---: |
| No edit | 0 | 29 | 1 |
| Full layer-14 swap | 11 | 3 | 17 |
| Matched smaller edit in original direction | 11 | 2 | 18 |
| Matched random null projection | 11 | 3 | 16 |
| **Rank-8 nuisance null projection** | **8** | **7** | **10** |
| Removed component alone, unmatched norm | 1 | 17 | 4 |

The nuisance projection recovered five non-target answers and lost no non-target answers against uniform shrinkage, but lost three Country hits and gained none. Against the matched random null it preserved four more non-target answers in aggregate, with three fewer Country hits. The reduction in norm was small (median retained fraction 0.985, range 0.962–0.996); changing direction, not just shrinking the edit, changed the observed tradeoff on this panel. The full swap yielded the donor city's non-target answer on 17/30 cases versus 1/30 without an edit, so many errors were donor-linked, not just inaccurate completions. We did not test whether the model still identified the recipient city. The remaining 23 losses among the 29 previously correct non-target examples are far from acceptable; one non-target case also improved versus no edit.

The separate receipt audit reproduced all 42 exact no-edit and full-swap suffixes from the earlier routing run, recomputed sequence scores under the upstream masks, checked reserve exclusion and verified equal per-pair norms across the matched arms. It also accepted a constructed consistent receipt and rejected four mutated receipts (dose, token IDs, score and pair ID). The optional donor-answer analysis retokenizes the already-scored pairs and makes no new model calls.

This is cross-fitted calibration evidence, not a held benchmark result. It neither establishes mechanistic localization nor beats tuned MDAS/HyperDAS. Keep it off the default path. A sensible next stage is a target-retaining objective tuned on calibration data, evaluated with paired entity-identity probes and a matched MDAS comparison before opening the reserve.

Raw receipt SHA-256: `ea12c9a3b8c0a7e54652a85178ad3effb0648a7dd384a894ee6ca96ba1dc2274`. See [raw receipt](selectivity-receipt.json), [paired audit](selectivity-audit.json), and [donor-answer analysis](selectivity-collateral.json).

```sh
python summarize_selectivity.py /tmp/selectivity.json "$PUBLIC" "$RAVEL" "$FP32"
```
