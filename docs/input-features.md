# Input features under equal activation supervision

The [data-budget experiment](activation-budget.md) found that more fit identities increased exact shifts for a fixed Fourier predictor but worsened native mean error. This study asks whether a different input map improves held predictions without changing the amount of evidence or the learning objective.

## Design

Freeze twelve fresh one-block modular-addition transformers at moduli 23 and 31, from root seeds 10427 and 11299. Nine reach exact arithmetic on the full grid; retain all twelve. For each site, fit the same 16 operand identities under every method. Test on transitions whose original and shifted edited identities are both held out, using the same queries across arms.

Each method regresses all key/value coordinates with the same ridge-regularized activation reconstruction objective, fixed ridge weight, and intercept. No held output labels or donor states enter the feature maps, training, or dose rule. Four maps each supply 16 columns:

- Lower Fourier bank: sine/cosine pairs at frequencies 1–8.
- Shifted Fourier bank: frequencies 4–11.
- Circular anchors: 16 evenly spaced integer landmarks, with fixed squared-exponential similarity on the circle at length 0.32. Center the features and match total feature energy to Fourier on the label-free token grid. This does not match their spectra or effective regularization.
- Shuffled anchors: assign the same circular feature vectors to a seeded permutation of token identities. It retains the same feature multiset and permutes the geometry relative to the target. There is one shuffle per checkpoint.

Score native deltas and deltas at the same prescribed half-dose, using signed-offset key/value magnitudes derived from the first six fit identities. Full donor replay and fixed-dose donor direction are privileged references. The mean circular distance is measured in residue steps; exact shifts and model-level paired effects are reported separately.

## Results

8,176 held queries. No edit: **0.06% exact / 2.986 mean error**. Full replay: **97.47% / 0.213**. Donor direction at fixed half-dose: **18.21% / 5.822**. Manual replay matched direct donor logits to within 0.000077.

| Feature map | Native exact | Native mean error | Fixed-dose exact | Fixed-dose mean error |
|---|---:|---:|---:|---:|
| Lower Fourier bank | 3.46% | 6.560 | 2.61% | 6.036 |
| Shifted Fourier bank | 3.57% | 6.871 | 2.05% | 6.087 |
| Circular anchors | 3.67% | 5.692 | 2.74% | 5.821 |
| Shuffled anchors | 2.92% | 6.609 | 2.43% | 6.228 |

Anchors reduced native mean error relative to lower Fourier in 11 of 12 checkpoints and relative to shuffled anchors in all twelve. At matched size, the corresponding counts were eight and nine. Pooled mean error favored anchors over both controls in both seed groups; exact rates did not consistently favor anchors over Fourier. At native size, anchors also reduced held displacement squared error relative to displacement energy (keys and values: 1.65/1.82 versus 2.47/2.63 for lower Fourier). Ratios above one mean zero displacement still reconstructs better under this metric.

Anchors produced smaller native edits than the Fourier baseline, which can explain part of the native result. The improvement persisted at fixed size, but every learned edit still had much higher mean error than no edit. Even the donor direction was weak at this half-dose. This supports circular geometry over the tested shuffle for this task; it does not establish reliable control or identify a mechanism.

## Next controlled comparison

Freeze the feature map and evidence budget, then compare training losses on independent targets. Keep circular error against no edit as the primary outcome and exact shifts as a separate outcome. Note any additional labeled intervention access used by an output-aware objective.

## Reproduction

Run the [Colab CPU notebook](../notebooks/input_features.ipynb), or execute:

```sh
python input_features.py --seed 10427 --output features-10427.json
python input_features.py --seed 11299 --output features-11299.json
```

[Summary data](../results/input_features_summary.json) · [Full Colab run records](../results/input_features_colab.json.gz)
