# Independent key and value doses

Does tying key and value edit magnitudes explain why the compact editor failed to beat no edit? The previous [factorial study](objectives-factorial.md) assigned both blocks the same multiplier. This test widened that menu without changing how the editor predicts directions.

## Design

Two Colab CPU runs trained eight fresh modular-addition transformers, four each at moduli 23 and 31. All eight solved their full arithmetic grids. The models were then frozen. Edit fitting used 16 operand identities and circular-anchor ridge features. Both endpoints of each validation and evaluation transition were drawn from their own disjoint identity sets. The unchanged operand was swept across the grid. These are held intervention transitions, not unseen arithmetic inputs for the base transformer.

Each block was unit-normalized and scaled by a fit-only, offset-specific reference before the dose multiplier was applied. The shared menu uses six diagonal pairs from {0, 1/16, 1/8, 1/4, 1/2, 1}; the separate menu uses all 36 pairs. Select the pair by validation mean circular error separately at each checkpoint and operand site. Ties go to the smaller total dose. Single-block menus and no edit are controls.

The donor-direction comparison replaces predicted directions with actual counterfactual activation differences while retaining the same fit-derived magnitudes. It requires donor states at inference, so it is a diagnostic, not a learned editor. Full donor replay restores the actual per-query block magnitudes. Both no-edit replay and full donor replay were checked against the corresponding unmodified model logits.

## Results

Pooled across 3,468 paired queries on 16 sites. The eight transformer checkpoints are the replication units.

| Method | Mean circular error ↓ | Exact shifts | Checkpoints better than no edit |
|---|---:|---:|---:|
| No edit | 3.305 | 0 | — |
| Ridge, shared dose | 3.371 | 21 | 0/8 |
| Ridge, separate doses | 3.385 | 20 | 0/8 |
| Ridge, key only | 3.320 | 6 | 0/8 |
| Ridge, value only | 3.392 | 20 | 0/8 |
| Actual donor directions, shared dose | 2.252 | 2,471 | 6/8 |
| Actual donor directions, separate doses | 2.252 | 2,471 | 6/8 |
| Full donor replay | 0.000 | 3,468 | 8/8 |

Separate ridge dosing selected a nonzero pair at 5 of 16 sites and harmed 107 queries while improving 24, compared with 94 harmed and 21 improved under shared dosing. This is a small pooled deterioration, not a replicated improvement. Donor directions with the same scaling and dose menus lowered mean error by 31.9%, despite one checkpoint getting worse and one tying no edit.

An answer-aware selector choosing one pair per site on held labels reached 3.281 mean error with ridge directions. An answer-aware selector choosing a pair per query reached 2.150, with 370 exact shifts (10.67%). The per-query result is a ceiling on this finite menu, not a general lower bound on error or an attainable policy. Its gap to the validation-selected editor leaves room for query-specific selection, but its exact-hit ceiling and the donor-direction contrast both argue against another scalar sweep as the main intervention.

## Next experiment

Hold the feature map, dose menu, and validation split fixed. Vary the number of labeled activation-transition examples, then test whether a calibrated direction estimator closes the gap to actual donor directions. Match the number of calibration labels across predictors and reserve entirely new checkpoints for evaluation.

## Reproduce

Run the [Colab notebook](../notebooks/block_dose.ipynb) on CPU or use a checkout with NumPy and PyTorch:

```sh
python block_dose.py --root 14731 --output block-dose-14731.json
python block_dose.py --root 19301 --output block-dose-19301.json
```

See [pooled counts and per-checkpoint error totals](../results/block_dose_summary.json). The notebook writes both full dose grids and an export containing the two run records.
