# Mechanism Twins

Mechanism Twins studies when two models with the same observed predictions can be distinguished by testing what their predictions depend on. It is a standalone experiment in the [Applied Machine Hermeneutics](https://github.com/EF-Code/applied-machine-hermeneutics) research program.

[Research log](docs/research-log.md) tracks each hypothesis, result, and limitation.

## Semantic circuit-tracing fidelity

Inspired by circuit tracing, exact finite-difference graphs reconstruct held semantic counterfactuals but disagree on first-hidden compositional attribution. Context calibration does not outperform the local control consistently. See the [circuit fidelity audit](docs/semantic-circuit-tracing.md).

## Semantic causal audit

Two disjoint held-scene cohorts test learned shape/color relations against natural counterfactuals. Relation-matched directions detect more changed outcomes but violate invariants and shams; magnitude-matched controls reveal a tradeoff. See the [semantic causal audit](docs/semantic-causal.md).

## Causal observability and identifiability

Known-route, frozen regression twins demonstrate distinct reference effects with identical complete stored-state observations. On held comparisons, conventional paired calibration avoids false absence calls and outperforms the survivor gate. See the [causal audit](docs/causal-observability.md).

## Graph-certified transformer observability

A frozen vision transformer executed in ONNX Runtime validates complete-state erasure across actual consumed graph cuts. Deliberately incomplete CLS-only observations conceal changed downstream logits. See the [transformer audit](docs/transformer-observability.md) and [research map](docs/observability-literature.md). This is a measurement-validity result, not a learned circuit discovery.

## Frozen trained-checkpoint measurement floor

A pretrained MNIST classifier retains every observed predicted label under five precision regimes, yet cross-precision logit margins diverge enough to obscure small reference brightness contrasts. Independent sham calibration reduces false calls at the cost of sensitivity. See the [trained-checkpoint report](docs/frozen-mnist-floor.md).

## Boundary-conditioned observability

A factorial audit of two frozen classifiers separates exact stored-state erasure from uncertain numerical contrasts. Condition-matched paired-residual calibration reduces missed intervals and wrong signs relative to all-pair calibration, and independent input/activation storage comparisons localize lost resolution. See the [observability protocol and empirical results](docs/precision-observability.md). This remains a controlled numerical diagnostic, not learned circuit identification.

## Independent architecture measurement floor

A second frozen trained classifier reproduced the cross-precision measurement problem. The NumPy CNN agrees with ONNX Runtime on all 1,024 fresh predictions. Its F16 input storage completely erases the smallest tested brightness change, and an unchanged-image threshold can substantially miscalibrate after a brightness shift. See the [CNN precision-floor report](docs/frozen-cnn-floor.md). This is a numerical measurement study, not learned mechanism identification.

## Storage-precision measurement floor

A frozen synthetic control distinguishes true signed effects from storage-rounding artifacts. Separately calibrated sham thresholds reduce false calls but can make meaningful effects undetectable. See the [measurement-floor report](docs/storage-floor.md). This is not a live checkpoint measurement.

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
