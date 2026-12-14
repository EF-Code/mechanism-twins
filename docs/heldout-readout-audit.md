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
