# Storage-precision measurement floor

A new diagnostic line following the modular-addition compact-edit experiments. Question: can a numerical storage artifact masquerade as a nonzero causal effect in an otherwise frozen system? This is a designed linear control, not a measurement of a trained transformer or GPU.

## Protocol

Three linear readouts depend on a rule signal, a shortcut signal, or their mixture (coefficients 1/0, 0/1, 0.8/0.2). Inputs make the two signals agree, so their real-arithmetic logits are identical. The 14 nuisance coordinates have zero analytic weight. Each of 32 independent seeds draws an orthogonal basis and 64 sign contexts. A diagonal scale multiplies nuisance coordinates by 1, 32 or 1024 before rotating them into storage coordinates. The matching readout uses the inverse coordinate transform; no model is trained or changed between conditions.

A nuisance sign reversal and changes to an unused signal provide known-zero controls; fractional and full changes to an active signal provide exact signed positive controls. Each intervention is rendered in storage coordinates afresh. Both activation and readout are cast to the named storage dtype, then converted back to float64 for the dot product. This isolates rounding in operands but does not model native arithmetic kernels, numerical nondeterminism, or full transformer inference. Identical replay is separately checked and always returns exactly the same number.

For each precision/scale combination, use 16 calibration seeds to choose an absolute threshold equal to the largest observed sham magnitude (or 1e-6, whichever is larger). Assess it on 16 disjoint seeds, compared with an uncalibrated 1e-6 threshold. A positive is counted only if the measured effect exceeds the threshold and has the known sign; wrong-sign calls are reported separately. Each condition has 9,216 held nulls and 12,288 held positives. The independent seed, not the individual query, is the replication unit. The calibration maximum is a descriptive empirical threshold, not a guarantee of out-of-distribution error control.

This deliberately separates storage precision from computation, in the spirit of [PyTorch numerical accuracy guidance](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) and [Mixed Precision Training](https://arxiv.org/abs/1710.03740), which distinguish low-precision operands from accumulator precision.

## Results

CPU, NumPy 2.3.5. Two full runs reproduced the same result. Counts below are from held seeds only.

| Nuisance scale | Storage | Fixed false calls | Calibrated false calls | Calibrated correctly detected positives |
|---:|---|---:|---:|---:|
| 1 | float64 | 0 | 0 | 12,288 |
| 1 | float32 | 0 | 0 | 12,288 |
| 1 | float16 | 9,189 | 2 | 12,288 |
| 32 | float64 | 0 | 0 | 12,288 |
| 32 | float32 | 3,454 | 4 | 12,288 |
| 32 | float16 | 9,215 | 3 | 11,265 |
| 1024 | float64 | 0 | 0 | 12,288 |
| 1024 | float32 | 9,023 | 0 | 12,288 |
| 1024 | float16 | 9,008 | 1 | 1,629 |

Float16 with the largest nuisance scale exposes the tradeoff: an uncalibrated threshold makes 638 wrong-sign positive calls and 9,008 false null calls. The sham-calibrated threshold reduces these to zero and one, respectively, but detects only 13.3% of correct-sign positive contrasts. The held maximum null error reaches 2.0053 even though all analytical sham effects equal zero; the calibration maximum is 1.8436. A reduction in false calls is not increased sensitivity or recovered semantics. Float32 has no calibrated false calls at scale 1024 on these held seeds, but has four at scale 32; this does not establish a general error bound.

The JSON records each seed's null maximum and its count of false, correct-sign and wrong-sign calls. Under the calibrated thresholds, float16 false calls occurred on 2/16, 3/16 and 1/16 held seeds at scales 1, 32 and 1024 respectively. All FP64 measurements stayed within 1e-10 of exact on the self-test; every FP64 contrast passed the 1e-6 held decision threshold.

## Reproduce

Requires Python 3.10+ and NumPy (the archived run used 2.3.5).

```sh
python storage_floor.py --self-test
python storage_floor.py > storage-floor.json
```

See [archived held results](../results/storage_floor.json). Floating-point implementations and QR conventions may not be bitwise identical between machines.

## Next validation gate

Use this fixture to verify a future live-model instrument before drawing causal conclusions: keep the checkpoint and exact prompts fixed; collect identity-repeat and semantic-zero controls in each actual hardware/storage/accumulation regime; calibrate on disjoint controls; and quantify whether known positive contrast magnitudes survive the floor. Treat an ambiguous effect as below resolution, not proof of no dependency. This experiment alone supplies no estimate of real checkpoint noise, nor a claim that FP16 necessarily fails on trained networks.
