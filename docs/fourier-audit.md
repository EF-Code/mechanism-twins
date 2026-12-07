# Fourier audit: damage is not circuit identification

The [transformer transfer experiment](transformer-transfer.md) measured how well a forecast predicts interventions. This audit tests a different claim: do directions associated with Fourier components of the modular sum behave like a distinguished addition circuit under direct intervention?

## Protocol

We retrained twelve one-block modular-addition transformers on Colab CPU, six at modulus 23 and six at modulus 31, reusing the earlier source and initialization seeds. These are fresh fits, not identical checkpoints: training steps and output fingerprints differed from the earlier run. Eleven fit the entire addition table perfectly; one fit 99.43%. All models were correct on the 3,798 pairs reserved for this intervention evaluation. Those pairs were held out from selecting the intervention, not from fitting the original addition task.

For each target and each of two stages, we fit sine/cosine directions to the answer-token activations on a sum-stratified fit split, picked the two frequencies with highest reconstruction gain on a separate clean split, and evaluated the resulting four-dimensional subspace on the third split. We tested immediately after attention and immediately before the linear readout. The basis uses the known arithmetic labels; this is a test of a proposed representation, not blind mechanism discovery.

An ablation replaces the projected activation with its fit-set mean. A donor swap copies only the projected coordinates from a different-sum example. The control interventions were:

- **Principal components (PCA):** the four directions with most clean variation, attenuated so ablation removes the same mean squared activation on the fit set as the full Fourier ablation.
- **Random directions:** four-dimensional random subspaces. For the low-energy comparison, attenuate the *Fourier* ablation until its fit-set energy equals the average random ablation energy. Also report the nearest-energy random draws from 384 candidates; those were still weaker in energy and are not described as matched.
- **Fourier of operand difference:** fit using the same procedure but label inputs by `(a-b) mod p` instead of `(a+b) mod p`. This tests whether the result distinguishes the proposed arithmetic variable from another equally balanced modular variable. This control is rank-matched, not energy-matched.

The energy match is set on the fit split and refers to ablations, not to the magnitude of donor swaps. Donor swaps use the same recipient/donor pairs across methods.

## Results

Equal-weight means across the twelve targets. With unpatched accuracy at 100%, accuracy loss is in percentage points.

| Intervention | Accuracy loss after attention | Accuracy loss before readout | Donor sum after attention | Donor sum before readout |
|---|---:|---:|---:|---:|
| Sum Fourier | 86.3 | 86.6 | 28.1% | 47.8% |
| PCA, matched to full Fourier ablation energy | 85.4 | 82.3 | 30.9% | 44.3% |
| Difference Fourier | 81.1 | 68.2 | 18.8% | 25.5% |
| Sum Fourier, attenuated to random ablation energy | 46.4 | 10.5 | 4.5% | 4.0% |
| Rank-matched random directions | 19.3 | 18.7 | 1.5% | 1.3% |

The full Fourier removal strongly affected accuracy, but so did the energy-matched PCA control. Immediately after attention, PCA made the output follow the donor more often than the Fourier swap. Before readout, the Fourier swap had a small advantage over PCA, but followed the donor on fewer than half the examples.

The low-energy result depended on the intervention point: an attenuated Fourier ablation was more damaging than its random comparison after attention in **12/12** networks, and less damaging before readout in **12/12**. Equal edit magnitude did not make the two interventions equivalent, nor did it yield the same ranking at both stages.

## Conclusion

The sum-associated directions carry information that matters to the model. These tests do **not** isolate a uniquely Fourier addition circuit or show that the four-dimensional subspace alone computes the sum. Most of the full-ablation damage was reproducible with a label-free alternative, and changing the edit strength or stage changed the specificity result. A useful follow-up is an explicitly compositional intervention: change one operand's proposed phase while holding the other fixed, test the predicted sum shift on reserved pairs, and compare against a label-free intervention with matched damage.

This is an independent controlled extension inspired by [Nanda et al., Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217), not a replication of their full circuit analysis.

## Reproduce

[Run the notebook in Colab](https://colab.research.google.com/github/EF-Code/mechanism-twins/blob/main/notebooks/fourier_audit.ipynb). It embeds and hashes the experiment source. See the [summary](../results/fourier_audit_summary.json) and [full control-level results](../results/fourier_audit_colab.json.gz).
