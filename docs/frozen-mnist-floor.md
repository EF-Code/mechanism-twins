# Frozen-checkpoint precision floor

This follows the [designed storage-floor control](storage-floor.md) with an actual trained neural checkpoint. The question is whether cross-precision numerical differences between identical observations can be mistaken for meaningful output changes. This is **not** a measurement of a large language model or a learned internal algorithm.

## Sources and protocol

- [dacorvo/mnist-mlp](https://huggingface.co/dacorvo/mnist-mlp), Apache-2.0, immutable revision [7ed1e96d182395fd7380ea8495b9eb2364ce9dc1](https://huggingface.co/dacorvo/mnist-mlp/tree/7ed1e96d182395fd7380ea8495b9eb2364ce9dc1). The actual F32 safetensors file has 269,322 parameters (784→256→256→10 dense network with ReLU). The archived SHA-256 is 59dfd2968fc0c60192c8e41ecff29f9271ec625684c9c3368ceae4166d089aec.
- MNIST official test images and labels, using the [CVDF public mirror](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz). The compressed-file SHA-256 digests are recorded in [results](../results/frozen_mnist_floor.json), also verified before inference.
- Reimplement the three published dense operations and ReLUs directly in NumPy; no remote Python or pickle execution. Use the documented image normalization (0–255 to 0–1, subtract 0.1307, divide by 0.3081). Measure pre-softmax logits, not probabilities. No fitting or weight updates.
- A fixed random permutation (seed 8345) gives 256 calibration images and 256 disjoint held test images, explicitly listed in the archived JSON. Use true-label logit minus mean of the other nine logits as a fixed scalar observation. Labels are supplied by MNIST, not selected by the model.
- Round weights, biases, input and each hidden activation to the named storage precision. Convert operands to the named matrix-computation precision, using NumPy matmul and bias addition. This isolates storage rounding versus float32/float64 compute, but does not assert the internal arithmetic of GPU kernels. The F64/F64 reference uses the same original F32 checkpoint weights promoted to F64; it is a numerical reference, not an exact mathematical oracle.
- Same-image cross-precision sham: compare the measured margin in each regime with the F64/F64 reference margin for the **identical image**. Calibrate the absolute detection threshold as the largest sham magnitude on the calibration set, with a minimum 1e-6. Assess held shams independently. This is deterministic numerical distortion, not an estimate of stochastic noise.
- Benign positive controls: deterministic global darkening at 0.001%, 0.01%, 0.1%, 1%, and 10% on held images. The reference signed contrast is the F64/F64 margin difference; compare a measured darkened margin against the unchanged F64/F64 margin. The output change's direction is determined by the F64/F64 reference, with no assumed semantic effect. A call is correct if it has that sign and exceeds the fixed or calibrated threshold. This deliberately tests potentially confounded cross-precision contrasts. Within-regime paired contrast error is reported separately, without asserting that the cross-regime threshold calibrates it.
- Check identical repeated batched execution separately from singleton-versus-batch logits using 16 identical held inputs. The full evaluation was executed twice in the same CPU process, with one BLAS/OpenMP thread; the JSON matched exactly. This is an execution repeat, not an independent machine or backend reproduction.

The analysis draws on [PyTorch numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) and [Mixed Precision Training](https://arxiv.org/abs/1710.03740), which motivate distinguishing operand precision, accumulation/reduction, and operation ordering. Neither source validates this checkpoint-specific threshold.

## Held results

The F64/F64 reference classified 249/256 images correctly (97.27%); all four lower-precision variants had identical argmax labels. Despite that behavioral agreement, their scalar measurement floors differ.

| Storage/compute | Sham max abs | Calibrated threshold | Fixed false calls | Calibrated false calls | Singleton vs batch max logit difference |
|---|---:|---:|---:|---:|---:|
| F64/F64 | 0 | 1e-6 | 0/256 | 0/256 | 2.13e-14 |
| F32/F64 | 7.53e-7 | 1e-6 | 0/256 | 0/256 | 1.42e-14 |
| F32/F32 | 1.17e-5 | 1.63e-5 | 197/256 | 0/256 | 1.14e-5 |
| F16/F64 | 0.01251 | 0.01341 | 256/256 | 0/256 | 0 |
| F16/F32 | 0.01251 | 0.01350 | 256/256 | 0/256 | 0.000679 |

Every same-shape repeated batched execution had exactly zero logit difference. The cross-precision result is therefore not run-to-run randomness. Shape changes can affect arithmetic even within a single precision regime, as the singleton comparison shows. F64 compute barely changed the F16 storage floor here; promoting arithmetic cannot undo information already rounded during storage.

### Detection after sham calibration

All 256 reference brightness contrasts are nonzero at each dose. Below, cells count correctly signed contrasts detected out of 256.

| Storage/compute | 0.001% | 0.01% | 0.1% | 1% | 10% |
|---|---:|---:|---:|---:|---:|
| F64/F64 | 256 | 256 | 256 | 256 | 256 |
| F32/F64 | 256 | 256 | 256 | 256 | 256 |
| F32/F32 | 255 | 256 | 256 | 256 | 256 |
| F16/F64 | 0 | 1 | 224 | 255 | 256 |
| F16/F32 | 0 | 1 | 224 | 255 | 256 |

Zero calibrated wrong-sign calls in all conditions. At the weakest dose, F16/F32 with the fixed threshold produced 233 wrong-sign calls and 23 correct calls. Calibrating eliminates these wrong-sign calls but also eliminates all detectable positives. The mean reference absolute effect for this dose was 0.000210, well below the numerical floor. This is an abstention tradeoff, not recovery of true internal effects.

The within-regime paired MAE (instead of the mixed-regime contrast) for the weakest dose was approximately 0.000389 with F16/F32, versus 0.003720 for the cross-regime contrast. At 0.01%, the within-regime paired MAE was worse (0.004167 versus 0.001985), so keeping the same precision does not guarantee that paired measurements cancel rounding. All dose-specific errors and fixed-threshold sign counts are retained in JSON.

## Reproduction and limits

Requires Python 3.10+, NumPy 2.3.5 for the archived run, internet access to the pinned public inputs, and no GPU.

```sh
python3 frozen_mnist_floor.py --self-test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 frozen_mnist_floor.py --verify-repeat > frozen-mnist-floor.json
```

The self-test checks the contrast classifier and independently calculable sparse-network inference. The full run checks file hashes, all six tensor layouts, IDX headers/lengths, disjoint index sets, finite logits, reference classification accuracy, and repeated-output equality when requested. It does not execute the publisher's Python implementation or independently compare logits against PyTorch. There is one checkpoint and one held cohort; the empirical training-free calibration threshold is not a general confidence bound. No real accelerator behavior, transformer, or model semantics is inferred.

Next gate: repeat on a second independently trained checkpoint and a genuinely different architecture, then compare an established framework's frozen-mode outputs against reference arithmetic with identical prompts and same-regime controls.
