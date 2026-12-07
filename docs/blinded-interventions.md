# Blinded activation-patch prediction

## Question

Can a predictor trained on other networks improve on a simple baseline when both have the same 32-example intervention calibration budget on a previously unseen target? The primary outcome is mean absolute error (MAE) when predicting the signed change in the target's pre-sigmoid logit.

## Design

For each of two root seeds, fit 54 small neural networks: 27 for interpreter training, 9 for validation, and 18 for testing. All target networks use a single hidden layer of width 24, but test task/activation pairs (multiplexer/ReLU and four-bit parity/GELU) are absent from training and validation. Task and activation change together, so their contributions cannot be separated in this run.

The input representation exposes a Boolean rule bit and a proxy bit in a six-dimensional space with four nuisance coordinates. The bits always agree in clean observational samples. Three training curricula mask the two bits at different rates before the representation is rotated. Each target sees a different orthogonal rotation; it receives no latent-coordinate or curriculum labels. The prediction methods receive neither the rotation nor the original channel identities. These are independently optimized targets over fixed synthetic features, not independently learned feature encoders. The three curricula encourage different dependencies but do not assert ground-truth internal mechanisms.

At evaluation, each target contributes 128 observational samples, 32 calibration patches, and 128 separate test patches. Each patch replaces one or two rotated coordinates of a recipient activation with values from an independently generated donor. All tested target models have observational rank 5 in a six-dimensional exposed space. This makes the ambiguity in ordinary observations explicit; coordinate patches can move the input away from the observational subspace.

## Access conditions and comparisons

| Method | Target-specific evidence |
|---|---|
| No-change reference | Predicts a logit change of zero. |
| Observational ridge | Fits unpatched activation/logit pairs and extrapolates to a patch. |
| Patch-calibrated ridge | Updates the observational ridge gradient using 32 labeled calibration patches. |
| Learned residual | Adds a nonlinear correction to patch-calibrated ridge, trained on separate networks. It uses the unpatched recipient and donor scores plus geometric summaries of the patch. |

The two calibrated methods use the same intervention labels. The learned method additionally uses unpatched endpoint scores as predictor features; the tables do not equate total forward-pass cost. Validation selects the interpreter epoch by MAE; test intervention labels are used only for scoring. The signed-delta MAE is primary. Direction accuracy on patches with an absolute target change of at least 0.1 is secondary and is included in the JSON.

## Results

| Method | Seed 173 | Seed 2718 |
|---|---:|---:|
| No change | 3.1602 | 2.9270 |
| Observational ridge | 0.8603 | 0.7044 |
| Patch-calibrated ridge | **0.4569** | 0.3865 |
| Learned residual | 0.4705 | **0.3728** |

Labeled calibration reduced ridge MAE by 46.9% and 45.1%, respectively. The learned correction did not consistently improve on calibrated ridge. The 95% percentile bootstrap intervals for learned-minus-ridge MAE were [0.0027, 0.0237] and [−0.0389, 0.0107]. The bootstrap resamples targets within the two fixed test families; it does not quantify uncertainty over new task families. Each seed scored 2,304 held-out patches. Do not interpret the patch count as the number of independent targets.

## Limits and next test

The experiment evaluates forecasts of specified interventions, not recovery of a unique algorithm. The target network topology, representation width, and intervention distribution are controlled. The two seeds share the same two test families. The next useful test is a calibration-budget sweep with separate task and architecture holdouts, including a non-neural baseline that can use the same unpatched scores as the learned method.

## Reproduce

Open [the portable Colab notebook](https://colab.research.google.com/github/EF-Code/mechanism-twins/blob/main/notebooks/blinded_interventions.ipynb) and select **Run all** on a CPU runtime. The notebook pins and hashes the executed source. See the [complete Colab reports](../results/rotated_targets_colab.json), including per-target and per-family metrics, source revision, and runtime versions.
