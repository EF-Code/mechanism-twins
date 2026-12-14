# Does the FP16 readout policy transfer to new prompts?

Freeze the BERT-Tiny checkpoint, storage layouts, thresholds and patch
procedure from the [earlier readout audit](fp16-readout-audit.md). Test six
new subject tokens crossed with eight new adjective pairs (48 slots), first
with the original sentence syntax and then with a shifted template that
moves the masked position and changes its immediate context (another 48
slots). The words do not appear as subjects or adjective tokens in either
calibration grid. Vocabulary validation does not measure the model's effects.

For each slot, use the unrounded FP32 activations and readout as the reference.
Test FP16 activation storage with separately stored token logits, contrast
pairs, and already-subtracted paired effects. Report sign changes, lost signs,
pair-order reversals, tied orders and error magnitude. Apply the published
original-grid thresholds without fitting on these results. Likewise report a
separate sensitivity analysis using the maxima from both earlier grids, not
from these new ones. Pair orders are within each adjective pair and template.
This is a storage-roundtrip experiment on one frozen model, not end-to-end
half-precision arithmetic or an estimate of deployment error rates.

```sh
OPENBLAS_NUM_THREADS=1 python heldout_readout_audit.py \
  --weights model.safetensors --vocab vocab.txt \
  --output results/heldout_readout_audit.json
```

## Results

All rows use FP16 activation storage and compare to the fully FP32 path.
Each cell shows reversals / new ties out of 120 strict within-pair orders.
Both templates use the same fresh vocabulary; comparisons across templates
are descriptive, not independent replications on new networks.

| Readout storage | Original syntax | Shifted syntax |
|---|---:|---:|
| Keep endpoints in FP32 | 0 / 0 | 1 / 0 |
| FP16 token logits before subtraction | 6 / 17 | 20 / 38 |
| FP16 contrasts before paired subtraction | 5 / 17 | 3 / 26 |
| FP16 paired effect after subtraction | 0 / 0 | 0 / 2 |

The paired-effect layout kept all 96 signs. It still created two tied
orders on the shifted template, so preserving raw ranks is not guaranteed.
The previously published margin screened 231 of 240 orders with zero
disagreements and screened all 96 signs with zero disagreements. The
nine unscreened orders require FP32 replay before making a rank claim.
These margins are screening thresholds, not formal error bounds.
Raw FP16 endpoints had 26 order reversals and 55 new ties, and their
errors exceeded the original calibration maximum in 10 of 96 held-out slots.

In this CPU storage-roundtrip comparison, shifting the template changed how
often raw endpoint rounding corrupted a decision. Store the paired effect
if compact output is necessary, and replay close calls in full FP32.
Retain unrounded endpoints whenever a later analysis will recompute the
contrast. The results do not cover new checkpoints or GPU kernels.
