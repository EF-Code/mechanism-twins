# Does the FP16 readout gate transfer from Tiny to Base?

Freeze the original BERT-Tiny calibration margin, the held-out prompts and
the FP32 measurement reference. Move to Google BERT-Base Uncased at pinned
revision `86b5e0934494bd15c9632b12f734a8a67f723594`, with the same WordPiece
vocabulary. Use the same position-specific opposite-adjective patch and the
same NumPy FP32 inference convention. Keep all model weights frozen.

On Base, patch both after encoder block 1 (the same absolute boundary as
Tiny) and after block 11 (the same number of downstream blocks, one).
Each boundary has an independent calibration grid of 32 original prompts
and 96 held-out slots, using the same two 48-slot prompt grids from the
[Tiny held-out test](heldout-readout-audit.md). The 96 slots per boundary
are repeated prompts across boundaries, not 192 independent prompts.
Block choice changes the intervention as well as the downstream path.

At each boundary compare FP16 activation storage with FP32 endpoints,
separately rounded FP16 endpoints, rounded FP16 contrasts, and storing
only the completed paired effect in FP16. Apply both the unchanged Tiny
thresholds and descriptive thresholds calibrated on the separate Base
original grid at the same boundary. Do not change thresholds after
examining the Base held-out results. Report accepted signs and pairwise
orders, accepted disagreements, unscreened cases, and unfiltered reversals
and ties. This is storage-roundtrip evaluation, not FP16 compute or a
cross-device deployment test.

## Reproduce

Download `model.safetensors`, `config.json` and `vocab.txt` from the
[pinned checkpoint](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594).
The runner verifies the weights and vocabulary hashes and checks the
inference configuration. From the checkout:

```sh
OPENBLAS_NUM_THREADS=2 python checkpoint_readout_transfer.py \
  --checkpoint /path/to/bert-base-assets \
  --out results/checkpoint_readout_transfer.json
```
