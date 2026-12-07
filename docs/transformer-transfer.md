# Transformer transfer: modular addition

Can a learned interpreter forecast activation-patch effects on small attention models it did not train on? This follow-up transfers within the same transformer architecture, from modulus 17 to independently trained models at moduli 23 and 31. It does not test transfer from the previous MLP interpreters or to general-purpose language models.

## Two distinct checks

**Known circuit.** A hand-built attention circuit sends each operand to a separate, position-masked head. Its square-activation arithmetic computes the real and imaginary components of the product of two unit-circle embeddings, and a cosine decoder reads the modular sum. The circuit predicted all 1,779 input pairs correctly across three moduli. Replacing both product coordinates moved the prediction to the donor sum in every case; erasing them made all logits zero. The executable check serves as a positive control for a specified internal mechanism. Its Fourier construction is motivated by [Nanda et al., Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217).

**Learned models.** In each Colab run, six independently initialized one-block, two-head transformers at modulus 17 generated interpreter training evidence and three at the same modulus generated validation evidence. The test set contained three independently trained transformers at each unseen modulus. All 12 test models fit their full addition grids, on which they were trained. One interpreter-training target fit only 71.97% of its grid and was retained. None of these accuracies is a held-out generalization result. The learned test models' centered logits had 53–81% of their squared energy in a shared profile when aligned by the correct sum. That is an output regularity, not proof that they implement the hand-built circuit.

## Evaluation

Predict the signed change in one fixed logit contrast: class 0 minus class floor(modulus/2). Capture the answer token after attention and before its nonlinear feed-forward block. Expose its 32 coordinates in a different orthogonal basis on each target. Each intervention copies 4, 8, or 16 coordinates from a donor, then resumes decoding. Ordinary observations, calibration patches, and evaluation patches draw operands from disjoint subsets of the target's training grid. The six calibration budgets reuse nested prefixes of the same patch labels and identical evaluation patches. Each seed contributes 1,152 evaluated patches per budget across six targets.

Calibrated ridge is a target-only fit. The shared linear and neural correctors train across other targets, using identical inputs, including the two unpatched endpoint scores. Zero calibration means no labeled interventions on the test target; it does not remove intervention labels from interpreter training.

## Results

Mean absolute error in the signed logit contrast, averaged equally over both runs. Lower is better.

| Target calibration patches | No change | Calibrated ridge | Shared linear | Shared neural |
|---:|---:|---:|---:|---:|
| 0 | 20.274 | 82.094 | 17.635 | 16.666 |
| 4 | 20.274 | 77.316 | 17.588 | 16.378 |
| 8 | 20.274 | 73.978 | 17.687 | 16.031 |
| 16 | 20.274 | 60.161 | 17.235 | 15.383 |
| 32 | 20.274 | 39.762 | 16.950 | 14.491 |
| 64 | 20.274 | 23.999 | 16.855 | 13.983 |

The neural model had lower aggregate MAE than the matched linear model in both runs at every budget. At zero target calibration, the advantage was 5.5% pooled (10 of 12 targets); at 64 patches it was 17.0% (12 of 12 targets). A descriptive paired bootstrap resampling targets within each fixed seed/modulus stratum gave intervals of [−2.147, 0.345] and [−3.951, −1.753] logit units for neural-minus-linear MAE at the two endpoints. These intervals do not account for selecting a different task, margin, or family of models. At zero calibration, the neural model was less accurate than the matched linear model at predicting the **direction** of nontrivial changes in both seeds. Its lower absolute error should not be read as a general improvement on every metric.

The target-only ridge was worse than predicting no change on the pooled metric even with 64 labels, making the matched shared linear model the relevant comparison. This is evidence about forecasting specific interventions on small learned transformers, not recovering their circuit. The next diagnostic would compare a proposed Fourier explanation against independent, targeted ablations in the learned targets rather than judging it from the output profile alone.

## Reproduce

[Open the CPU notebook in Colab](https://colab.research.google.com/github/EF-Code/mechanism-twins/blob/main/notebooks/transformer_transfer.ipynb). It embeds and checks the three source files. The [aggregate results](../results/transformer_transfer_summary.json) and [complete per-target archive](../results/transformer_transfer_colab.json.gz) preserve both runs. The pooled bootstrap uses 2,000 draws, seed 941, and resamples three target networks with replacement within each seed/modulus stratum; its unit is a target, not a patch.
