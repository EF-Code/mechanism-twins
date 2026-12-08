# Rank and activation evidence

Do low-rank counterfactual edits fail because the edit space is too small, or because the learner cannot infer the right displacement for an unseen token? This experiment compares two ways of choosing a displacement in the same fitted space. One sees actual held donor activations and serves only as a geometric reference. The other must predict them from earlier identities.

## Protocol

Train twelve fresh one-block, two-head models on modular-addition grids at moduli 23 and 31, using two root seeds (7307 and 8111). Keep all fits; ten reach exact full-grid accuracy. The intervention holdout excludes both the original and shifted identity of the edited operand. The unchanged operand is swept across the modulus. The original transformer trains on the complete arithmetic grid.

- Use nine fit identities at the small budget and twelve (modulus 23) or sixteen (modulus 31) at the larger budget. The smaller fit set is nested in the larger one. Both budgets use the same separate tuning identities and scored transitions.
- Mean-center by operand position and RMS-scale the key and value blocks on fit identities. Pool the two positions to fit a shared PCA basis at ranks 4, 8, and 16. Use the identity matrix as the full-coordinate control (64 coordinates; not a claim of intrinsic rank 64).
- **Donor projection:** project the actual held displacement into the retained space. It reads the held donor and is not a predictor or an optimized bound on useful interventions in that space.
- **Fit-only prediction:** regress the retained coordinates on fixed sine/cosine pairs for frequencies 1–8. Fit per operand position, choose ridge strength using tuning-identity activation reconstruction, and take the difference of the two predicted vectors. This predictor never reads held donor activations or tunes on held output labels.
- Report native displacement magnitude and a separate test where each nonzero block is scaled to half the fit-derived median displacement norm for its signed offset. Both directions receive the same prescribed block norms in the latter test. Block rescaling need not preserve the exact joint PCA space, so the native comparison is the clean subspace test.
- The primary evaluation pools 7,008 held queries over offsets ±1, ±3, ±5. Results are paired within checkpoint; individual probes are not independent. Check no edit and full replay against direct evaluation.

## Results

Larger fit budget. Each cell is **exact shift rate / mean circular error** (lower error is better). No edit scored **0.00% / 2.993**; full replay scored **98.23% / 0.161**. Manual replay matched direct substitution logits within 0.000180.

| Coordinates retained | Donor, native | Fit-only, native | Donor, fixed dose | Fit-only, fixed dose |
|---|---:|---:|---:|---:|
| 4 | 25.33% / 4.711 | 3.27% / 5.092 | 12.03% / 5.372 | 5.45% / 5.382 |
| 8 | 42.19% / 3.765 | 3.87% / 5.137 | 12.51% / 5.135 | 4.52% / 5.467 |
| 16 | 61.02% / 2.451 | 3.71% / 5.106 | 14.13% / 5.123 | 4.31% / 5.342 |
| All 64 | 98.23% / 0.161 | 3.72% / 5.106 | 16.32% / 4.982 | 4.30% / 5.339 |

At the larger budget, rank-16 native donor projections beat the fit-only predictor on exact shifts and error in all twelve checkpoints. The same direction of difference holds at nine fit identities. At matched half-dose, the donor succeeds more often at rank 16 in all twelve checkpoints and has lower error in eight; both pooled mean errors remain above no edit. Native rank-16 donor projections beat no edit on pooled error in both cohorts (2.639 vs. 2.933, and 2.277 vs. 3.049). Fixed rank-16 projections do not. Direction and the size at which it is applied both matter in this protocol.

Increasing the fit budget raises the native rank-16 donor exact rate from 49.03% to 61.02%, and the corresponding prediction from 2.58% to 3.71%; it does not reduce that predictor's pooled error. The donor control depends on a PCA basis fitted with the budget, so its improvement does not represent a gain from acquiring more held evidence. The predictor changes little when the coordinate projection is removed, implying that output rank by itself is not the limiting factor for this regression. That comparison does not isolate data scarcity from the periodic feature map, regularization, or the reconstruction objective.

## What would change the conclusion?

A predictor using independent evidence that reconstructs held donor displacements well enough to beat no edit on mean error **and** improves exact shifts across both fresh cohorts would support a useful intervention. If a future predictor closes the activation gap but not the output gap, evaluate task-aligned geometry separately. These experiments do not establish a unique mechanism or rule out richer predictors.

## Reproduction

Run the [Colab CPU notebook](../notebooks/rank_evidence.ipynb), or execute:

```sh
python rank_evidence.py --seed 7307 --output rank-7307.json
python rank_evidence.py --seed 8111 --output rank-8111.json
```

[Summary data](../results/rank_evidence_summary.json) · [Full Colab run records](../results/rank_evidence_colab.json.gz)
