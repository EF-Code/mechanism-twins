# Joint Fourier edits of keys and values

Can two fitted frequencies reproduce the effect of changing one operand's key and value together? The [key/value audit](key-value-audit.md) established the full replacement reference. Here the edit must extrapolate to operand identities omitted from the fit for the primary comparison.

## Design

- Freshly train twelve one-block, two-head modular-addition transformers on complete grids, with six per modulus (23 and 31) and root seeds 503 and 1201. All reach 100% grid accuracy. This study does not test held-out arithmetic training examples.
- Use the same held-identity splits and 10,182 signed shifts as v0.7. Hold out both the source and shifted operand identities from the activation fit and frequency selection; sweep the other operand. This reuses splits and seeds, not identical checkpoints.
- At each operand position, center keys and values using fit-token means and normalize the blocks by their fit-token RMS. Regress their concatenation on two sine/cosine pairs chosen by validation reconstruction error. The edit is the difference between predicted shifted and source vectors; non-edited slots and the query remain fixed and the softmax is recomputed.
- **Predictive comparator:** fit a rank-four PCA basis to the same fit-token table and interpolate the coordinates periodically between observed identities. Neither predictor reads the held-out donor activation to construct its edit. The PCA interpolation baseline uses fit tokens alone; Fourier additionally uses validation data to choose its frequency pair. This comparison matches rank before attenuation, not model class, tuning budget, or effective parameter count.
- **Donor-informed comparator:** project the actual donor-minus-source displacement into the same PCA subspace. It has additional evidence and is a geometric reference, not a predictive baseline.
- For matched comparisons, attenuate both proposals to the smaller norm independently for each key and value block on each probe. The paired scale depends on both edits. In particular, the oracle-matched Fourier arm is not a standalone donor-free result. Report unmatched comparisons too. Rank four describes the proposal before these per-block rescalings, not necessarily the resulting concatenated edit family.

## Results

Mean circular error is measured against the requested shifted sum; smaller is better. Exact rates pool the same probes for both methods in a row. Target comparisons below count trained models, not independent probes.

| Intervention | Exact hits | Exact rate | Mean circular error |
|---|---:|---:|---:|
| Unchanged prediction | 0 | 0.00% | 2.927 |
| Full key/value replay or full token replacement | 10,182 | 100.00% | 0.000 |
| Fourier, unmatched | 1,989 | 19.53% | 5.709 |
| Interpolated PCA, unmatched | 227 | 2.23% | 5.274 |
| Donor-informed PCA, unmatched | 1,896 | 18.62% | 5.705 |
| Fourier, matched to interpolated PCA | 685 | 6.73% | 5.187 |
| Interpolated PCA, matched to Fourier | 270 | 2.65% | 5.136 |
| Matched Fourier keys only | 98 | 0.96% | 3.635 |
| Matched Fourier values only | 555 | 5.45% | 4.810 |
| Fourier, matched to donor-informed PCA | 1,556 | 15.28% | 5.716 |
| Donor-informed PCA, matched to Fourier | 1,688 | 16.58% | 5.717 |
| Forward Fourier, matched to reverse | 1,887 | 18.53% | 5.655 |
| Reverse Fourier, matched to forward | 231 | 2.27% | 6.295 |

At matched norms, Fourier beat interpolation on exact shifts in 10 of 12 targets but on circular error in only 6 of 12. Donor-informed PCA had the higher pooled exact rate; exact-rate wins were split 6–6 by target. The forward and reverse controls produced the opposite of the requested shift in 254 and 2,126 probes respectively. Direction therefore matters, but every compact edit increased mean circular error compared with leaving the prediction unchanged. Full replay matched direct token substitution, with a maximum absolute logit difference below 0.0003.

The result supports a directional signal and a limited predictive advantage over interpolation. It does not establish a unique Fourier mechanism, reliable compositional control, or superiority over predictive baselines in general. A stronger follow-up would compare against a tuned periodic kernel under equal evidence and tuning budgets, using new checkpoint seeds.

## Reproduction

Run [the Colab notebook](../notebooks/joint_fourier.ipynb) on CPU, or run the following from the repository root with NumPy and PyTorch installed:

```sh
python joint_fourier.py --seed 503 --output joint-fourier-503.json
python joint_fourier.py --seed 1201 --output joint-fourier-1201.json
```

[Aggregate metrics](../results/joint_fourier_summary.json) · [Full Colab run records](../results/joint_fourier_colab.json.gz)
