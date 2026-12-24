# Frozen CNN: storage precision can erase a change before inference

The earlier [frozen MLP experiment](frozen-mnist-floor.md) and [held-cohort calibration audit](frozen-mnist-uncertainty.md) showed that a numerical measurement floor exists even when all predicted labels agree. This experiment asks whether the finding survives an independently trained convolutional classifier with different preprocessing. The [fixed protocol](frozen-cnn-floor-protocol.md) was written before evaluating the held results. This is a frozen numerical measurement study, not an intervention on a learned mechanism.

## Independent checkpoint and framework check

The [ONNX Model Zoo MNIST-12 checkpoint](https://huggingface.co/onnxmodelzoo/mnist-12/tree/1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5) contains 5,994 trained parameters, two convolution/ReLU/pooling blocks and a dense logit readout. The source specifies grayscale inputs scaled to [0,1], not the earlier MLP's standardized inputs. All checkpoint and data SHA-256 values were checked. Four disjoint cohorts contain 128 calibration and 128 held images each, excluding all 2,560 images used in previous frozen MLP audits. The archived indices permit exact reconstruction.

On all 1,024 unchanged images, original ONNX Runtime 1.23.2 CPU execution (graph optimizations disabled) agreed with the NumPy F32/F32 reimplementation on **1,024/1,024 predicted labels**. Reference accuracy was 1,016/1,024 (99.22%); maximum absolute logit difference was 1.72e-5 and mean difference 1.51e-6. This meets the prespecified parity gate. All five NumPy precision regimes also agreed on all 1,024 predictions. Same-shape repeat differences were exactly zero; varying singleton versus 32-sized batches produced up to 1.72e-5 logit disagreement in F32/F32, and up to 1.14e-5 in F16-storage/F32-compute. F64/F64 remains a promoted-weight numerical reference, not an exact oracle.

## Cross-precision nulls are not interchangeable

Pooled counts over four cohorts (512 held examples per row). Each row measures the F16-storage/F32-compute margin minus the reference margin for the **identical input** at that brightness; every exceedance is a null measurement, not a signal. The four cohorts use separate calibration thresholds. The fixed threshold is 1e-6.

| Darkening | Fixed | Unchanged rank | Matched rank | Unchanged maximum | Matched maximum |
|---|---:|---:|---:|---:|---:|
| 0 | 512 | 29 | 29 | 3 | 3 |
| 0.001% | 512 | 34 | 28 | 6 | 3 |
| 0.01% | 512 | 88 | 40 | 13 | 2 |
| 0.1% | 512 | 31 | 30 | 5 | 7 |
| 1% | 512 | 150 | 27 | 40 | 1 |
| 10% | 512 | 79 | 22 | 20 | 6 |

A particularly important difference from the previous MLP study: at 1% darkening, the unchanged-image rank threshold incorrectly called 150/512 identical-input comparisons (29.30%). Calibration at the same brightness reduced this to 27/512 (5.27%). The matched ranks range from 4.30–7.81% rather than exactly 5%; an exchangeability-based marginal bound does not guarantee coverage for each realized cohort. Even a matched maximum threshold does not rule out all future false calls. Reusing a threshold across brightness, preprocessing or architecture is not safe. The shared images across doses make rows correlated.

Promoting the CNN's F16-storage compute to F64 offered almost no help for unchanged-image error (mean absolute margins 0.0024903 versus 0.0024876 for F16/F32). Storage rounding, not only the accumulator, matters. F32/F32 error is much smaller (about 3.1e-6) but still exceeds the arbitrarily small fixed threshold on 404/512 unchanged held images.

## Paired contrasts: numerical error versus lost resolution

A benign positive control darkens the identical underlying test image. The reference difference supplies the direction; nothing about the image's semantic class is assumed to change. Pooled F16-storage/F32-compute results below use **the same unchanged rank threshold** for both contrast estimators. That threshold is not a formal uncertainty certificate for a paired effect.

| Darkening | Mean reference effect (abs.) | Cross-precision MAE | Same-regime paired MAE | Cross correct / wrong calls | Paired correct / wrong calls |
|---|---:|---:|---:|---:|---:|
| 0.001% | 0.0002453 | 0.0025989 | 0.0002453 | 1 / 28 | 0 / 0 |
| 0.01% | 0.0024531 | 0.0036205 | 0.0022749 | 3 / 15 | 4 / 0 |
| 0.1% | 0.0245310 | 0.0025212 | 0.0023720 | 510 / 0 | 510 / 0 |
| 1% | 0.2453283 | 0.0046084 | 0.0035714 | 512 / 0 | 512 / 0 |
| 10% | 2.4571695 | 0.0034034 | 0.0027470 | 512 / 0 | 512 / 0 |

The paired estimator is less error-prone here, but abstaining on a weak real contrast is not a successful detection. For example, 0.001% darkening yields an F64 change on every held image but no detected F16 paired changes. At the unchanged maximum threshold, cross-precision calls at this dose still include one correctly signed and two wrong-sign detections; paired calls remain zero. F32/F32 detects all 512 correctly at every positive dose with either threshold and either estimator in this experiment.

In the two hidden pooled activations at 0.001%, mean cross-precision sham RMS is approximately 1.01e-4 and 3.99e-4, versus reference-change RMS 6.69e-6 and 1.82e-5, respectively. Hidden measurements therefore have a floor too. These are descriptive per-layer norms, not evidence of a particular causal circuit or simultaneous layer significance.

### Post-hoc exhaustive input-storage diagnostic

Why does the weakest paired effect disappear? For the source preprocessing function `p → p/255` and every possible unsigned eight-bit pixel `p` in {0,...,255}, the following equality was verified by exhaustive enumeration:

```
float16(p / 255) == float16((p / 255) * (1 - 0.00001))
```

Consequently every image in this discrete alphabet supplies exactly the same stored input tensor at 0.001% darkening. A deterministic downstream computation depending only on that tensor and fixed parameters cannot distinguish the two stored inputs, regardless of higher accumulator precision. This is a conditional finite-alphabet argument, not a universal bound on floating-point measurements or on unquantized images. It explains the perfect cancellation and complete loss of the weak signal; no threshold can recover information already erased before the first layer.

| Darkening | Pixel levels changed by CNN preprocessing & F16 (of 256) | Held images with any stored input change (of 512) | Pixel levels changed under prior MLP preprocessing (of 256) |
|---|---:|---:|---:|
| 0.001% | 0 | 0 | 8 |
| 0.01% | 43 | 485 | 74 |
| 0.1% | 255 | 512 | 248 |
| 1% | 255 | 512 | 255 |
| 10% | 255 | 512 | 255 |

The same mathematical brightness operation and F16 storage do not have the same resolution after different preprocessing. The MLP column is a post-hoc input-alphabet calculation under its original standardization, not a new forward run or a comparison of learned circuits. All enumerated levels and held-image counts are in the separate [input-resolution results](../results/frozen_input_resolution.json).

## Reproduce

Use Python 3.10+; the exact run used NumPy 2.3.5, ONNX 1.19.1 and ONNX Runtime 1.23.2. The script checks the pinned model and data before evaluating; it downloads the public inputs only when a local `--inputs` directory is not supplied.

```sh
python -m pip install numpy==2.3.5 onnx==1.19.1 onnxruntime==1.23.2
python frozen_cnn_floor.py --self-test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python frozen_cnn_floor.py --verify-repeat > frozen-cnn-floor.json
python frozen_input_resolution.py > frozen-input-resolution.json
python -m unittest -v
```

The primary full run repeated exactly (same CPU process and deterministic inputs), including the independent framework parity check and all 120 calibration rows. Convolution/pooling controls use hand-computable fixtures. The primary run and post-hoc resolution diagnostic are recorded separately. No actual accelerator behavior, model training, LLM semantics, or detection of learned algorithms is claimed. One small MLP and a small independent CNN are now supported; larger models and different tasks remain untested.

**Next gate:** build a measurement protocol that first checks stored-input identifiability (or the corresponding precision boundary at a genuinely observed activation), then uses condition-matched calibration rather than a single global threshold. Establish this on held independent tasks and frameworks before any high-dimensional interpretation claims.
