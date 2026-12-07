# One-operand phase test: a directional effect, not an exact rule

The [Fourier subspace audit](fourier-audit.md) found that removing sum-associated directions damaged performance, but generic controls did much the same. This experiment asks for a more specific prediction: if one operand's internal phase changes by a signed offset, will the answer change by exactly that offset while the other operand stays fixed?

## Protocol

We retrained six one-block transformers for modulus 23 and six for modulus 31 in two Colab CPU runs. All 12 fit their full arithmetic tables. The intervention data are held out from the probes, not from the target-model training.

At each operand position, we fit sine/cosine coefficients to that token's learned attention-value vector. We selected the two frequencies with the best reconstruction gain on a disjoint token split. For an offset `d` in ±1, ±3, ±5, the intervention adds the fitted value at phase `a+d` minus the fitted value at `a`. Both operand identities on the edited side must be absent from fitting and selection. We exhaustively vary the other operand. This yields 10,076 probes across models and positions.

Only the selected operand's value changes: keys and attention weights stay fixed, as do values at the other positions. Manual attention replay matches the original logits to within 0.00030. For controls, we project the actual donor-value difference onto four principal components or four random directions. In each paired comparison, we attenuate both edits to the smaller per-example value-space norm, never amplifying them. PCA uses the actual donor-value difference but does not fit its directions to arithmetic labels. The opposite-sign control applies the fitted Fourier edit for `-d`, again matching value-space norm. Matching value-space norm does not assert that downstream effects are equally large.

The exact arithmetic reference rotates one complex unit-circle operand before multiplying, and returns the predicted result in all **17,880** distinct cases across the two operand positions and both moduli. In the learned models, ordinary whole-token substitution also returns the desired result in all 10,076 probes. The fixed-attention, full-value substitution checks how far a value-only edit can go without the intended low-rank restriction.

## Results

Pooled probe-weighted accuracy for the requested shifted sum. The probes are repeated within models, not 10,076 independent model replicates.

| Intervention | Exact intended shift |
|---|---:|
| Whole input-token substitution | 100.00% |
| Replace every value coordinate at fixed attention | 56.03% |
| Unattenuated two-frequency Fourier edit | 9.19% |
| Fourier edited at the PCA-matched norm | 7.67% |
| PCA edited at the same norm | 10.81% |
| Fourier edited at the random-matched norm | 2.65% |
| Random directions at the same norm | 1.31% |

PCA beat its paired Fourier comparator in **10 of 12** targets and in both seed aggregates. The random match uses a different norm from the PCA match; the two Fourier rates are not interchangeable.

The sign test did produce a directional effect. With the forward edit, outputs hit the intended shift **8.67%** of the time and hit the opposite shift **2.15%**. Reversing the phase edit reversed this preference: **2.32%** intended versus **9.51%** opposite. However, the unattenuated Fourier edit increased the mean circular distance to the requested answer from **3.00** with no edit to **6.18**. It produced more exact hits than doing nothing while worsening the typical distance to the desired output; an increase in hits alone is not enough to call it a reliable control.

## Interpretation

There is a detectable signed effect, but the fitted two-frequency value edit does not implement a reliable operand substitution. It fails to beat an energy-matched PCA comparator and fails far more often than it succeeds. This rules against the tested intervention at this location, not against Fourier structure elsewhere. A direct follow-up is to decompose the gap between full-token and full-value substitution by comparing value-only, key-only, and joint edits before fitting another low-rank explanation.

## Reproduce

[Open the Colab notebook](https://colab.research.google.com/github/EF-Code/mechanism-twins/blob/main/notebooks/phase_shift.ipynb). The notebook embeds and hashes its source files. See [the summary](../results/phase_shift_summary.json) and [the per-target, per-shift archive](../results/phase_shift_colab.json.gz).
