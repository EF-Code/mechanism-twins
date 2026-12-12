# FP8 and FP16 storage against FP32 live patch effects

On the same frozen BERT-Tiny checkpoint as the [direct precision audit](live-precision-audit.md), replay both existing grids of 32 live slots. No new prompts, patch locations, or training. The comparison casts activations to FP16 or to either FP8 type in [`ml_dtypes`](https://github.com/jax-ml/ml_dtypes#fp8), then expands them to FP32 before the rest of the forward pass. This is a CPU activation-storage experiment, not an FP8 arithmetic, kernel, latency, or end-to-end inference benchmark.

Each FP8 type is tested with a raw cast and with absmax scaling. The scaled path uses one FP32 scale per unchanged token; the replaced token and its donor share a scale from their joint maximum. The scale sees activations but not logits or measured effects. The raw and scaled arms use the same paired baseline and patch readout. No out-of-range values were encountered beyond float32 arithmetic tolerance. The stored scales' memory overhead and implementation costs are not benchmarked.

| Storage | RMS error vs FP32, original / disjoint (logits) | Sign reversals, original / disjoint (of 32) | Subject-order reversals, original / disjoint (of 48) |
|---|---:|---:|---:|
| FP16 | 0.0000208 / 0.0000187 | 0 / 0 | 0 / 0 |
| E4M3FN raw | 0.002504 / 0.002800 | 0 / 2 | 8 / 11 |
| E4M3FN scaled | 0.001667 / 0.002766 | 0 / 0 | 4 / 9 |
| E5M2 raw | 0.005607 / 0.006178 | 0 / 2 | 19 / 15 |
| E5M2 scaled | 0.005316 / 0.004921 | 0 / 3 | 19 / 10 |

FP32 and FP16 reproduce the previous audit's individual effects exactly. Scaled E4M3FN has the lowest RMS among the FP8 arms on both grids, but about 80× and 148× the FP16 error. Its zero sign reversals do not establish accurate magnitudes: 12 of 32 disjoint-grid effects had more than 10% relative error, compared with one in FP16. Ranks compare subjects within the same adjective pair, not across different readouts.

## Exploratory screening

Choose the FP8 variant by RMS on the original grid only, and use its largest observed absolute error (0.004342 logits) as a provisional margin for signs and twice that margin (0.008683 logits) for orders. On the disjoint grid, scaled E4M3FN resolved 28/32 signs and 8/48 orders; all resolved decisions agreed with FP32. This is not a certified bound: six individual disjoint errors exceeded the original margin. Both grids have been used in earlier studies, and this result is descriptive, not an estimate for new prompts or hardware.

Use FP16 storage for working effect summaries on this fixture and FP32 for final small-effect or close-order decisions. Scaled E4M3FN is an optional coarse preview only; precision-sensitive decisions require replay. Report the exact FP8 type and scale policy.

## Reproduce

Use the checkpoint and vocabulary in the [frozen model audit](frozen-noise-audit.md), which are verified by SHA-256 on load. Install NumPy, SciPy, and `ml_dtypes==0.5.3`.

```sh
python -m unittest -v test_fp8_live_audit
OPENBLAS_NUM_THREADS=1 python fp8_live_audit.py \
  --weights model.safetensors --vocab vocab.txt --output fp8_live_audit.json
```

[Machine-readable results](../results/fp8_live_audit.json) include all paired effects, ordering reversals, and screening counts.
