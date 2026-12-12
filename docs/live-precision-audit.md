# Live patch precision against FP32

A control is not needed to measure storage error when an uncompressed run
is available. This audit replays the same 32 live patches from each of the
[original](frozen-noise-audit.md) and [disjoint](matched-storage-controls.md)
BERT-Tiny grids, with no new identifying slots. The pinned model, readout,
patch site, and prompts are unchanged. The grids are reported separately.

For each slot and storage format, run four paired conditions: FP32
throughout, round-trip storage at the patched token only, at all other
tokens only, or at all tokens. The recipient token and its donor use the
same format in each paired effect; all subsequent model arithmetic is FP32.
The error is the stored live effect minus its FP32 counterpart. The two
one-region deviations and the residual interaction sum to the full error
for each cell. Their individual RMS values need not sum. These are
deterministic numerical differences on CPU, not stochastic noise.

| Grid | Storage | Live RMS error (logits) | Max absolute error | Sign reversals | Subject-order reversals |
|---|---|---:|---:|---:|---:|
| Original | FP16 | 0.00002079 | 0.00005388 | 0 / 32 | 0 / 48 |
| Original | BF16 | 0.00019002 | 0.00069952 | 0 / 32 | 0 / 48 |
| Disjoint | FP16 | 0.00001871 | 0.00005221 | 0 / 32 | 0 / 48 |
| Disjoint | BF16 | 0.00017923 | 0.00038242 | 0 / 32 | 1 / 48 |

Order comparisons use signed effects between subjects with the same
adjective pair, not rankings across different readouts. The sole reversal
was `song` versus `play` for `clean/dirty`: a signed gap of
+0.00006795 logits in FP32 became −0.00021744 in BF16. No ties were
introduced. Relative error on individual nonzero effects reached 13.6%
in FP16 and 22.1% in BF16 on the disjoint grid. Small absolute error
therefore did not guarantee an accurate small effect or a stable ranking.

Both regions mattered. In BF16 the patch-site-only error RMS was 0.000124
and 0.000132 logits across the two grids; the other-token-only error RMS
was 0.000139 and 0.000100. The interaction RMS was about 0.0000033 in both.
Quantizing only the replaced token would miss a comparably large source
of error. The results do not set a universal precision threshold or
cover end-to-end mixed precision, other checkpoints, or other hardware.
Use direct FP32 verification when a conclusion hinges on a small effect
or a narrow ranking gap.

## Reproduce

Use the checkpoint and vocabulary documented in the [frozen model audit](frozen-noise-audit.md).
The entry point verifies both SHA-256 digests.

```sh
python -m unittest -v test_live_precision_audit
OPENBLAS_NUM_THREADS=1 python live_precision_audit.py \
  --weights model.safetensors --vocab vocab.txt --output live_precision_audit.json
```

[Machine-readable data](../results/live_precision_audit.json) include every
reference and stored effect and the exact reversed comparison.
