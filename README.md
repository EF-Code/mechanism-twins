# Mechanism Twins

Mechanism Twins studies when two models with the same observed predictions can be distinguished by testing what their predictions depend on. It is a standalone experiment in the [Applied Machine Hermeneutics](https://github.com/EF-Code/applied-machine-hermeneutics) research program.

[Research log](docs/research-log.md) tracks each hypothesis, result, and limitation.

## Blinded discrimination with matched decoys

Across two synthetic replications, four patches selected for candidate disagreement identified the exact hidden hypothesis on 66.3% and 67.7% of gated-interaction targets, compared with 36.3% and 39.7% for random patches. The reject option rarely detected a close missing candidate. See the [benchmark and its limits](docs/blind-discrimination.md).

The [near-miss follow-up](docs/near-absence.md) tested a reject option based on the candidate response span. It detected 30–32% of close omissions with 32 patches on gated-interaction targets, versus 8–10% for the original residual. Most close omissions still went undetected.

## Live patch precision

On two fixed BERT-Tiny patch grids, [direct FP32 comparisons](docs/live-precision-audit.md) found one BF16 ordering reversal despite no sign reversals. Rounding the tokens outside the patch site also contributed materially to the error.

The [FP8 follow-up](docs/fp8-live-audit.md) found that scaled E4M3FN preserved the tested effect signs but reversed 13 within-pair rankings. FP16 retained every tested rank.

The [FP16 readout audit](docs/fp16-readout-audit.md) found that storing individual logits in FP16 reversed 10 of 96 within-pair orders on FP16-stored activations. Rounding only the paired effect preserved all tested orders.

## Independent key and value doses

On eight fresh modular-addition transformers, separate validation-selected doses did not improve the compact editor. Actual donor directions lowered mean circular error by 31.9% under the same scaling. See the [block-dose report](docs/block-dose.md).

## Key/value audit

On the modular-addition task, value-only edits recovered many counterfactual outputs, but joint key and value edits reproduced whole-token substitution. Removing the mixed attention term sharply reduced exact success. See the [factorial intervention report](docs/key-value-audit.md).

## One-operand phase test

Changing the proposed phase of one operand shifted outputs in the predicted direction more often than in the opposite direction, but exact shifts were rare and an energy-matched PCA control did better. See the [phase test report](docs/phase-shift.md).

## Fourier subspace audit

Deleting directions associated with the modular sum sharply reduced accuracy, but an energy-matched principal-component control caused nearly as much damage. The result depended on where and how strongly the intervention was applied. See the [Fourier audit](docs/fourier-audit.md).

## Transformer transfer

Two Colab runs tested intervention forecasts on independently trained modular-addition transformers at unseen moduli. The neural predictor improved absolute error over a feature-matched linear predictor, but did not consistently improve direction accuracy. An independent Fourier circuit supplies an exact positive control. See the [transformer transfer report](docs/transformer-transfer.md).

## Calibration sweep

Two Colab runs crossed task and architecture holdouts at six target-specific calibration budgets. The trained neural predictor improved pooled mean absolute error over two linear comparisons at every budget in both runs. See the [calibration sweep report](docs/calibration-sweep.md) for the comparison, scope, and reproduction instructions.

## Blinded target experiment

Two Colab runs tested prediction of signed logit changes on unseen synthetic targets with rotated activations. A 32-patch calibration set cut ridge error by roughly 45–47% relative to fitting only ordinary observations. A learned nonlinear correction did not consistently beat calibrated ridge. See the [methods and results](docs/blinded-interventions.md), [complete reports](results/rotated_targets_colab.json), and [Colab notebook](https://colab.research.google.com/github/EF-Code/mechanism-twins/blob/main/notebooks/blinded_interventions.ipynb).

## Controlled XOR pilot

The model receives three bits: two inputs whose XOR is the target, and a shortcut bit. A fixed ReLU encoder exposes both signals. The classifiers share a fitted logistic readout scale; their access to the two signals is set by construction. When the shortcut equals XOR, all three models produce exactly the same logits on all four possible inputs in that regime.

| Classifier | Correct when signals agree | Correct when signals disagree | Flips after rule patch | Flips after shortcut patch |
|---|---:|---:|---:|---:|
| Rule-only | 4/4 | 4/4 | 8/8 | 0/8 |
| Shortcut-only | 4/4 | 0/4 | 0/8 | 8/8 |
| Mixed control | 4/4 | 4/4 | 8/8 | 0/8 |

The mixed model is a check on the metric: patching the shortcut changed its **logit** without flipping its **label**. Counting flips alone would have missed a causal dependency. All same-label sham patches had zero effect. The denominators are exhaustive counts in a toy problem, not estimates from a sampled population.

## Reproduce

Requires Python 3.10 or later. No external packages or downloaded data.

```sh
python3 pilot.py
python3 -m unittest -v
```

See the [machine-readable results](results/controlled_xor.json) and [experimental protocol](docs/protocol.md).

## Scope

The XOR pilot is a controlled validation fixture, not a benchmark of trained interpreters. The dependencies are intentionally built into the models and the patch locations are known. The blinded target experiment above tests intervention prediction with hidden rotations, but does not validate recovery of an internal algorithm.

