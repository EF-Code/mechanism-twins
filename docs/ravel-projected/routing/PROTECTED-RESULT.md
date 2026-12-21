# Protecting target gradients recovers switches, not city-name retention

The [fixed diagnostic](PROTECTED-PROTOCOL.md) ran on the same 42 public RAVEL train-file calibration pairs in three recipient-format folds. None of the 28 reserve cases or canonical evaluation rows were scored. The run took 282 seconds with the pinned original TinyLlama FP32 checkpoint.

| Edit | Country switches / 12 | Unrelated answers preserved / 30 | Recipient name repeated / 12 | Both switch and name retained / 12 |
| --- | ---: | ---: | ---: | ---: |
| No edit | 0 | 29 | 12 | 0 |
| Full swap | 11 | 3 | 4 | 4 |
| Ordinary nuisance null | 8 | 7 | 6 | 4 |
| **Target-protected nuisance null** | **10** | **7** | **5** | **4** |
| Remove half the ordinary null component | 11 | 4 | 5 | 4 |

The three projected arms use the same final per-pair edit norm. Protecting the learned target directions recovered two intended switches without losing an earlier switch versus the ordinary null. The non-target total was unchanged, with one gain and one loss. It still broke 23 of 29 no-edit-correct unrelated answers. The half-null control recovered one more switch than protection but kept three fewer unrelated answers. These are tradeoffs, not dominance over every control.

For the city probe, the table uses the short repeat format, which the clean model answered on all 12 pairs. The other prespecified format was not informative: the model correctly repeated none of its 12 names even with no edit. Every edited arm matched the donor's name in one of 12 short-repeat cases; most missing recipient names were not clean substitutions with the donor name. All four edited arms achieved the same joint count across the Country prompt and short repeat prompt. This weak proxy does not prove entity identity changed or remained intact. It does rule out crediting the extra Country switches as additional joint successes on these probes.

The receipt audit required exact token parity for the three recycled baselines (no edit, full swap and ordinary null), recomputed scores from token IDs, checked norm matching and reserve exclusion, and verified name scores from decoded text. A constructed valid receipt passed; four dose, prefix-score and token-ID mutations failed as intended. Data SHA-256: `6b00b12e99a3b29b105475638c85497b5c526dd04a1fdaa48374d3a0575df43f`. See [raw receipt](protected-receipt.json) and [audit](protected-audit.json).

Do not unlock the reserve or publish on this result. The next useful change is to optimize against a qualified city-retention check, not simply raise the Country objective. Compare that objective to a tuned MDAS control on a larger development set before locking an independent test.
