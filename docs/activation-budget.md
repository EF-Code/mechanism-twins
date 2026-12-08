# Activation evidence budget

This is the first of three controlled checks following the [rank and evidence diagnostic](rank-evidence.md): vary the amount of data, then vary input features, then vary the training objective. Here only the number of fit identities changes.

## Design

Train twelve fresh one-block transformers on full modular-addition grids at moduli 23 and 31 (roots 9127 and 9829); retain all fits, including one that was not exact on the full grid. Use a seeded identity ordering and nested budgets of 6, 9, 12, and 16 fit identities. At modulus 31 also test 23. The original and shifted edited identities are held out from the predictor; the other operand runs over its full range. The holdout is for the editor, not for the original transformer. All budgets use the same queries within each target and position.

Fit unrestricted key/value coordinates using the same 16 sine/cosine features (frequencies 1–8) at each budget. Use ridge-regularized mean squared activation error with the penalty fixed per example. Do not tune the predictor or magnitudes on held data. Evaluate both native edits and edits normalized per block to a common half-dose derived from the first six fit identities for every arm. Report no edit and actual donor replay separately. Donor states provide evaluation references, not predictive inputs.

## Results

On the 6,972 primary queries shared across moduli, no edit scored **0.19% exact / 2.817 mean circular error**; full donor replay scored **97.06% / 0.121**. Manual replay matched direct donor logits within 0.000112.

| Fit identities | Native exact | Native mean error | Fixed-dose exact | Fixed-dose mean error |
|---|---:|---:|---:|---:|
| 6 | 1.56% | 4.798 | 2.45% | 5.651 |
| 9 | 2.17% | 5.583 | 2.17% | 5.567 |
| 12 | 3.03% | 6.127 | 2.52% | 5.543 |
| 16 | 4.30% | 6.222 | 2.68% | 5.511 |

At native magnitude, 16 identities beat six on exact hits in ten checkpoints and tied in two, but mean error worsened in eleven. Native mean block norms rose from 4.27/5.30 (keys/values) to 12.29/14.22. Relative squared displacement error, with a zero displacement scoring 1.0, worsened from 1.08/1.23 to 2.68/2.54. The pooled cosine to actual donor displacements also fell. At fixed size, the 6-to-16 change was much smaller: mean error fell in eight checkpoints, tied in one and worsened in three, but stayed well above no edit in both seed groups. Even the actual donor direction at this fixed half-dose had pooled error 5.247; native donor replay was much better.

The 23-identity setting applies only at modulus 31 (3,844 paired queries). Native exact hits rose from 157 to 159 compared with 16 identities on those same queries, and error fell from 7.205 to 6.754. The no-edit reference there was 2.871.

**Conclusion:** More labels alone did not make this predictor useful. The native exact-hit gain accompanied larger edits and worse reconstruction of the held displacement, not better directions. The controlled magnitude result shows only a small relative improvement and remains worse than no edit. These results apply to this fixed feature map and regularization, not to the value of data under every learner. The next stage compares input representations with the data budget and objective held fixed.

## Reproduction

Run the [Colab notebook](../notebooks/activation_budget.ipynb) on CPU, or execute:

```sh
python activation_budget.py --seed 9127 --output budget-9127.json
python activation_budget.py --seed 9829 --output budget-9829.json
```

[Summary data](../results/activation_budget_summary.json) · [Full Colab run records](../results/activation_budget_colab.json.gz)
