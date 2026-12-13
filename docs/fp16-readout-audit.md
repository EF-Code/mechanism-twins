# Subtract before storing live patch readouts

The [activation precision audit](live-precision-audit.md) left the output calculation and storage uncompressed. An instrumented run may also record half-precision logits and compute effects later. This audit isolates that additional source of error on the **same 64 identifying slots** (two grids of 32) and the same hash-verified BERT-Tiny checkpoint. No weights, prompts, patch sites or targets changed.

Each measurement uses four token logits: positive and negative for the baseline, and positive and negative for the patched input. The effect is the patched contrast minus the baseline contrast. The comparison crosses FP32 or FP16 activation storage with four output layouts:

1. Keep both token logits in FP32 and compute the effect as in the earlier audit.
2. Round each token logit to FP16 before making either contrast.
3. Compute each contrast first; round the two contrasts before computing the effect.
4. Compute the entire paired effect first, then store just the effect in FP16.

All casts are storage round trips. Inference and the token-logit subtractions are FP32; the final paired subtraction uses Python float, matching the earlier audit. This is not an FP16 arithmetic, accelerator, memory-throughput or speed benchmark. The uncompressed reference and FP16-activation/FP32-readout effects exactly reproduce the two earlier grids on this CPU run.

## Results

Errors are relative to the fully uncompressed path. Subject orders compare only effects with the same adjective pair. There are 64 nonzero signs and 96 strict within-pair orders in total. Reversals and ties are distinct failures.

| Activations | Stored readout | RMS error, original / disjoint (logits) | Sign reversals / signs erased (of 64) | Orders reversed / turned into ties (of 96) |
|---|---|---:|---:|---:|
| FP32 | Individual FP16 logits | 0.002132 / 0.001860 | 1 / 3 | 11 / 20 |
| FP32 | FP16 baseline/patched contrasts | 0.000594 / 0.000842 | 0 / 0 | 1 / 7 |
| FP32 | FP16 paired effect | 0.00000734 / 0.00000619 | 0 / 0 | 0 / 0 |
| FP16 | FP32 readout | 0.00002079 / 0.00001871 | 0 / 0 | 0 / 0 |
| FP16 | Individual FP16 logits | 0.001645 / 0.001714 | 0 / 2 | 10 / 18 |
| FP16 | FP16 baseline/patched contrasts | 0.000755 / 0.000840 | 0 / 1 | 1 / 5 |
| FP16 | FP16 paired effect | 0.00002396 / 0.00001911 | 0 / 0 | 0 / 0 |

For example, with FP32 activations, rounding only the raw token logits changed the `show` subject’s `calm/angry` effect from −0.00008059 to +0.00390625 logits. Both the scale and the sign changed without any change in the underlying FP32 inference. This is cancellation after coarse rounding, not a change in the model’s mechanism.

With FP16 activations plus a stored FP16 paired effect, one disjoint effect still had more than 10% relative error. Preserving ranks and signs does not establish accurate magnitudes. For a descriptive screening check, set a sign margin equal to the maximum absolute error on the original grid and an order margin twice that value. On the disjoint grid, storing the paired effect screened 32/32 signs and 47/48 orders, with no wrong screened decisions. Storing raw logits screened only 29/32 signs and 10/48 orders, and three disjoint effect errors exceeded its calibration margin. These already-studied grids have shared prompt syntax and one checkpoint. Neither margin is a bound or a prediction of performance on a new model or runtime.

**Working policy:** Use FP16 activation storage if needed, but keep raw endpoint logits in FP32 through the paired subtraction. For compact logs, store the paired effect, not separately rounded logits or contrasts. Keep full FP32 replay for small effects, narrow gaps, and any result used to support a mechanism claim. Use FP32 endpoints if a downstream consumer needs to change the contrast or reproduce the full readout. No new patch slots are needed to make this change.

## Reproduce

Use the [pinned BERT-Tiny files](frozen-noise-audit.md); the loader checks both SHA-256 hashes.

```sh
python -m unittest -v test_fp16_readout_audit
OPENBLAS_NUM_THREADS=1 python fp16_readout_audit.py \
  --weights model.safetensors --vocab vocab.txt --output fp16_readout_audit.json
```

The [machine-readable report](../results/fp16_readout_audit.json) contains all unrounded endpoint logits, all eight effect grids, decision counts and the screening results. The repository driver does not switch any deployment to FP16 output storage.
