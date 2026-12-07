# Calibration sweep: task and architecture shift

This experiment asks whether training across networks improves prediction of the signed change in a target's logit after an activation patch. It follows the [blinded Colab study](blinded-interventions.md): instead of changing task and architecture together at one calibration budget, it crosses the two shifts and varies the number of labeled interventions.

## Design

- **Targets:** Two Colab CPU runs (seeds 409 and 8191), each with 18 training, 9 validation, and 48 test networks. All test networks have independently sampled parameters and training data. The four test conditions have 12 targets each per seed.
- **Crossed holdouts:** The interpreter trains on one-hidden-layer tanh networks solving XOR, majority and an AND/OR rule. Test tasks are either seen (XOR and majority) or unseen (multiplexer and four-bit parity). Test depth is either seen (one hidden layer) or unseen (two). Both depths use tanh and have 185 trainable parameters. Validation uses only seen tasks and seen depth; neither held-out task nor the held-out depth is used to select hyperparameters.
- **Exposed representation:** Each target uses a different orthogonal rotation of six features: a rule bit, a proxy bit, and the four original bits with noise. The original bits retain task-specific structure even for tasks with the same target balance. Three route-dropout curricula shape learning. Ordinary inputs make rule and proxy agree, and the observed coordinates have rank five for every tested target. Patches replace one or two rotated coordinates with a donor's values; they can leave that observational subspace.
- **Budgets:** Each target has 128 ordinary observations, a single ordered set of 64 labeled calibration patches, and 128 independently generated evaluation patches. At each budget, methods use the same prefix of calibration patches and are scored on the same evaluation patches. Zero budget means zero labeled patches **on that target**, not zero patches in training or zero unpatched observations.
- **Baselines:** Calibrated ridge uses target-specific observations and the calibration prefix. Shared linear and shared neural each learn a correction to ridge from other targets. They use the same input features, including the unpatched recipient and donor scores, and the same labeled calibration patches. Penalty and epoch are chosen on the validation targets.

## Results

Mean absolute error (MAE) of signed logit changes; lower is better. The table averages the two seeds equally.

| Target calibration patches | Calibrated ridge | Shared linear | Shared neural |
|---:|---:|---:|---:|
| 0 | 1.349 | 1.304 | 0.913 |
| 4 | 1.288 | 1.231 | 0.952 |
| 8 | 1.205 | 1.172 | 0.948 |
| 16 | 1.122 | 1.122 | 0.912 |
| 32 | 1.006 | 1.071 | 0.803 |
| 64 | 0.951 | 1.056 | 0.752 |

The neural correction had lower pooled MAE than both linear comparisons at every budget in both runs. At zero target calibration it reduced pooled error by **31.5% and 28.4%** relative to the shared linear model with identical features. Pooled zero-calibration neural MAE was also lower than pooled ridge MAE with 64 patches in both runs; this did not hold uniformly across the four conditions. More calibration was not uniformly better for the neural predictor.

### Separate shifts

Each cell shows MAE as **calibrated ridge / shared linear / shared neural**, averaged over the two seeds.

| Test condition | Zero calibration | 64 calibration patches |
|---|---:|---:|
| Seen task, seen depth | 1.135 / 1.095 / 0.750 | 0.775 / 0.868 / 0.500 |
| Unseen task, seen depth | 1.006 / 0.974 / 0.635 | 0.704 / 0.779 / 0.413 |
| Seen task, unseen depth | 1.693 / 1.643 / 1.195 | 1.235 / 1.357 / 1.121 |
| Unseen task, unseen depth | 1.564 / 1.506 / 1.072 | 1.089 / 1.220 / 0.972 |

Moving from one to two hidden layers increased neural prediction error in both task groups at the two endpoint budgets in both seeds. The neural model beat both comparisons in 47 of 48 seed × condition × budget summaries. The exception was seed 409 with both task and depth unseen, at 16 patches (neural 1.307; calibrated ridge 1.267; shared linear 1.282). These summaries reuse targets and patches across budgets and are not 48 independent replications.

## Interpretation

This is evidence that a cross-target nonlinear predictor can help under this synthetic protocol. It does not show unique mechanism recovery or transfer to large language models. The two seeds use the same two unseen tasks and the same one unseen depth. Absolute difficulty differs between target groups; the comparison does not establish a general penalty for architecture shift. The change from the earlier experiment also included a different target representation and training setup, so the two studies do not isolate why the neural predictor had a more consistent advantage here.

## Reproduce

Open [the Colab notebook](https://colab.research.google.com/github/EF-Code/mechanism-twins/blob/main/notebooks/calibration_sweep.ipynb) and run all cells on CPU. Both source files are embedded and checked by SHA-256. The [aggregate metrics](../results/calibration_sweep_summary.json) are readable directly, and the [compressed complete report](../results/calibration_sweep_colab.json.gz) includes per-target results. The executable source is [calibration_sweep.py](../calibration_sweep.py).
