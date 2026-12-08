# Training objectives and combined variants

This report completes the [data-budget](activation-budget.md), [input-feature](input-features.md), and training-objective sequence. The loss comparison is followed by a separate factorial experiment on disjoint model seeds. Both were run on Colab CPU.

## Protocol

Train full-grid modular-addition transformers at moduli 23 and 31 and freeze their weights. Hold both the old and shifted identities of the edited operand out of fitting and dose selection, sweeping the unchanged operand. This tests intervention generalization, not unseen arithmetic examples for the transformer.

Use the same full-coordinate linear key/value map within each feature configuration. Start every iterative loss from its corresponding closed-form activation ridge solution. Normalize key/value blocks independently to one quarter of a prescribed reference magnitude derived from the first six fit identities, shared by all methods at each site and offset. Train edited output losses at that dose. Separately pick a dose for each method from the same validation menu, including zero; never tune on held examples.

- **Ridge:** fit activation vectors under squared error and regularization. This is the original reconstruction baseline.
- **Angular reconstruction:** use fit-transition donor directions and minimize mean cosine loss between proposed and observed block directions. This provides an optimization-matched activation control.
- **Circular objective:** minimize expected normalized circular distance under temperature-two softmax plus 0.1 times cross-entropy through the frozen model; use the same fit transitions as the angular control. It additionally uses shifted output labels on fit transitions and differentiable replay.
- **Mixed:** add 0.25 times the angular loss to the circular objective. Iterative methods use the same 72-step optimizer protocol and equivalent weight-deviation penalty.

Measure mean circular error, exact hits, and counts improved or harmed versus no edit. Full donor replay and donor direction at fixed dose use held donor states as diagnostic controls only.

## Stage 3: Change the objective only

Twelve fresh checkpoints, 5,820 paired probes, 16 fit identities, and the same 16 circular-anchor inputs. Eleven checkpoints reach perfect full-grid accuracy. No edit gives **0.07% exact / 3.022 error**. Full donor replay gives **99.21% / 0.058**. Even actual donor directions at the prescribed quarter-dose give **2.13% / 5.001**.

| Objective | Fixed-dose exact | Fixed-dose mean error | Validation-selected exact | Validation-selected mean error |
|---|---:|---:|---:|---:|
| Activation ridge | 0.64% | 4.711 | 0.07% | 3.021 |
| Angular reconstruction | 0.65% | 4.840 | 0.15% | 3.023 |
| Circular | 0.84% | 5.001 | 0.07% | 3.026 |
| Mixed | 0.91% | 5.009 | 0.07% | 3.024 |

The circular objective had higher fixed-dose mean error than ridge in 11 of 12 checkpoints. The mixed objective had higher error in ten. Both seed groups show the same pooled mean-error ordering between ridge and the output-aware arms. Dose tuning chose zero at 22 of 24 circular sites and 23 of 24 mixed sites. Neither output-aware arm beat no edit on any checkpoint after tuning.

## Combine all three changes

Eight independent checkpoints (all perfect on the full arithmetic grid), 3,344 paired queries. Cross **6 or 16 fit identities × Fourier or circular anchors × 4 objectives**. The 6-identity sets are nested within the 16-identity sets. The primary result uses the same quarter-dose for every arm. No edit gives **0% exact / 2.778 error**; full donor replay gives **100% / 0**. The quarter-dose donor direction gives **3.32% / 4.123**.

Each cell is **exact rate / mean circular error**. Rows and columns provide all one-factor reversions and their combinations.

| Data and features | Ridge | Angular | Circular | Mixed |
|---|---:|---:|---:|---:|
| 6 identities, Fourier (original settings in first column) | 0.54% / 4.137 | 0.57% / 4.122 | 1.85% / 4.348 | 1.91% / 4.384 |
| 6 identities, anchors | 1.08% / 4.025 | 1.08% / 4.018 | 1.88% / 4.218 | 1.94% / 4.190 |
| 16 identities, Fourier | 1.14% / 4.105 | 1.44% / 4.214 | 2.06% / 4.394 | 2.03% / 4.355 |
| 16 identities, anchors | 1.38% / 3.781 | 1.50% / 3.947 | 2.84% / 4.189 | 2.96% / 4.176 |

The all-three mixed variant increases exact hits from 18 to 99 versus the original combination, but mean error worsens slightly (4.137 to 4.176). Its mean-error improvement over original occurs in only three checkpoints; five get worse. Reverting only the objective to ridge reduces mean error to 3.781, the best learned fixed-dose arm, with 46 rather than 99 exact hits. Both are worse than no edit. The gain in exact mixed hits is concentrated in one seed group (7 and 92), not a repeatable all-around gain. Validation sets the full mixed combination to zero dose at all 16 sites; no tuned arm improves pooled mean error or produces an exact shift.

Averaged over the other factors in the ridge-versus-mixed comparison, extra fit data reduces fixed-dose error by 0.080 and the anchor map by 0.202. Changing ridge to mixed increases error by 0.264 while adding 1.18 percentage points of exact hits. These are descriptive, paired factorial contrasts, not causal generalizations beyond the tested checkpoints or confidence intervals. Model seeds are the replication unit, not probes.

## Synthesis

More data, different features, and changing the loss are distinguishable interventions. More fit data can increase the native edit amplitude and exact-hit count without better reconstruction. Circular anchors improve relative error over Fourier and shuffled features, not absolute utility versus no edit. Optimizing shifted output loss can obtain more exact hits while making the average prediction worse. Combining the changes preserves that trade-off. The experiment does not show a useful low-dose editor, a learned circuit, or a bound on what a different intervention architecture can do.

## Reproduction

Run [the Colab CPU notebook](../notebooks/objectives_factorial.ipynb) or, from a checkout with NumPy and PyTorch:

```sh
python objectives_factorial.py --seed 12101 --phase objective --output objective-12101.json
python objectives_factorial.py --seed 12839 --phase objective --output objective-12839.json
python objectives_factorial.py --seed 12101 --phase factorial --output factorial-12101.json
python objectives_factorial.py --seed 12839 --phase factorial --output factorial-12839.json
```

[Summary data and contrasts](../results/objectives_factorial_summary.json) · [Full Colab run records](../results/objectives_factorial_colab.json.gz)
