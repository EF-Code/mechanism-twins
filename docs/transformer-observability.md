# Graph-certified observability in a frozen vision transformer

This audit extends the [two-classifier study](precision-observability.md) to actual ONNX Runtime execution. It tests a precise prerequisite for mechanistic measurements: an observed state must contain all of the information passed to the deterministic suffix if equality of that state is to imply equality of the suffix. See the [prespecified protocol](transformer-observability-protocol.md) and [literature map](observability-literature.md).

## Evidence

The independently published frozen MNIST ViT has 139,018 parameters and four transformer blocks. We tested 1,024 fresh images, excluding 4,608 previously sampled images, with four independent calibration/held splits. The eight storage configurations retain F32 operator arithmetic; F16 denotes explicit storage rounding and restoration, not native half-precision kernels.

- Removing any of six full-state cut tensors from graph dependency propagation disconnects the image from logits. Removing the first pre-attention normalization output does not, because the residual bypass remains.
- Original and uncast instrumented actual ORT logits matched bit for bit on all 1,024 original images. Original accuracy was 1,013/1,024; the separate promoted-F64 ONNX ReferenceEvaluator agreed on all predictions. Maximum absolute logit discrepancy was 1.164e-5; mean 9.335e-7.
- All 9,942 complete-cut erasures across calibration and held observations (including identical-input controls) satisfied exact downstream equality. The sham controls all erased at the input.
- We rejected a preliminary audit when its observed uncast input did not consistently match identical-image shams. The corrected instrumentation uses a consumed identity node, retains feed buffers, copies outputs and checks each emitted input against the submitted tensor or its exact half-storage round-trip. Both full corrected runs agreed exactly.

### Non-sham held observations

The 20,480 observations are repeated image/configuration/condition pairs, not independent subjects.

| Earliest complete-state erasure | Count |
|---|---:|
| Input | 752 |
| Embedding residual | 172 |
| Block 0 residual | 30 |
| Block 1 residual | 12 |
| Block 2 residual | 5 |
| Block 3 residual | 0 |
| **Total erasures** | **971** |
| Survivors | 19,509 |

Every erased non-sham pair had a nonzero F64 reference margin contrast. Erasure means no observed response is available from that execution, not that the higher-precision effect vanishes.

The incomplete embedding-CLS-only negative control reports equality for every held pair. In **19,488 of 20,480** non-sham pairs, the CLS token was identical while the complete embedding and actual logits differed. This is expected for a learned CLS embedding before attention; it is a deliberately simple counterexample to treating partial-state equality as evidence of full-state erasure, not a new transformer mechanism. Another 21 pairs had equal logits without equality at any of the observed full cuts. Complete-cut equality is sufficient, not necessary, for equal output.

### Calibrated survivor decisions

| Method | Missed reference intervals | Correct signs resolved | Wrong signs / reference zero | Indeterminate |
|---|---:|---:|---:|---:|
| Transferred single-input rank | 795 (4.08%) | 5,986 | 53 | 13,470 |
| Matched paired all-example rank | 1,098 (5.63%) | 8,091 | 178 | 11,240 |
| Matched paired survivor rank | 1,062 (5.44%) | 8,081 | 167 | 11,261 |

All denominators for interval coverage are the same 19,509 held survivors; unresolved and erased are distinct. Survivor-specific calibration gives a modest improvement relative to matched all-example calibration, but misses still exceed the nominal 5% descriptively. Compared with transferred calibration it resolves more correct signs and more wrong signs. It is not an unqualified win. The 1e-6 absolute interval floor limits some otherwise small reference contrasts.

At 0.001% darkening and all-F16 storage, 75 of 512 held pairs erased; 64 at input, 11 at embedding. At the same clipped brightening magnitude 228 erased, including 23 after embedding. The asymmetry is real for this model/preprocessing/conditions; do not generalize it to every quantized model.

## Structural interpretation

For a deterministic fixed-shape graph with a single varying input, if a consumed tensor disconnects every input-to-output dependency path and that tensor is bitwise equal between two runs, the remainder of the graph has identical inputs where they depend on the varied input. Thus its output is equal, provided operations, parameters, runtime context and other inputs remain fixed. The test checks the consumed representation and the resulting equality, not merely a conceptual residual boundary. This is a straightforward sufficient-condition argument, not a theorem about semantic interpretability or a historically novel theorem.

The next test should be a known causal abstraction with an independent intervention oracle, evaluating incorrect mechanism inferences against conventional full-state measurements on held-out tasks. A large number of synthetic precision trials is not a substitute for ground-truth causal validity. No learned circuit discovery, general quantization recommendation, production acceleration or frontier breakthrough is established by this audit.

## Reproduction

Use a clean Python environment with numpy 2.3.5, onnx 1.19.1, and onnxruntime 1.23.2. The script pins the external checkpoint hash and fetches the MNIST test data through the existing loader when no input directory is supplied. Checkpoint bytes are not redistributed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python transformer_observability.py --self-test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python transformer_observability.py --verify-repeat > transformer_observability.json
gzip -n -9 -c transformer_observability.json > transformer_observability.json.gz
cmp transformer_observability.json.gz results/transformer_observability.json.gz
```

The stored [complete results](../results/transformer_observability.json.gz) contain cohort splits, original graph cuts, consumed tensor names, versions, parity checks and all 192 condition/configuration/cohort rows. The existing 11 unit tests and graph-cut self-checks pass. Exact archive reproduction is specific to the recorded environment; other runtimes should report their own results.
