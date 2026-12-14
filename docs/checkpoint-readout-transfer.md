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

## Results

All 192 held-out slots (96 per boundary) yielded nonzero reference effects
and 480 strict within-adjective subject orders. Counts are paired across
precision layouts and are not independent samples across patch depths.

| With FP16 activations | Reversed / tied orders out of 480 | Accepted by unchanged Tiny margin; wrong | Accepted by Base site-local margin; wrong |
|---|---:|---:|---:|
| FP32 readout | 0 / 0 | 480; 0 | 477; 0 |
| Store individual logits in FP16 | 1 / 0 | 473; 1 | 464; 0 |
| Store baseline/patched contrasts in FP16 | 0 / 3 | 469; 0 | 472; 0 |
| Store the completed paired effect in FP16 | 0 / 0 | 480; 0 | 475; 0 |

All four layouts preserved every sign, and both gates screened all 192
signs without disagreement. This is a much wider-gap readout than the
Tiny held-out comparison; a correct ordering does not by itself validate
the error margin.

**The storage rule transferred; the numerical margin did not.** For the
paired-effect layout, the Tiny absolute calibration margin was
0.00005865 logits. The Base error exceeded it at 90/96 early-site slots
and 80/96 late-site slots. The separate Base calibrations set margins
of 0.00373411 early and 0.00079751 late (about 64 and 14 times the Tiny
margin). Those site-local margins screened 238/240 early and 237/240
late orders, without errors. One early-slot absolute error exceeded even
its Base calibration maximum; these empirical maxima are not formal
bounds. Use a calibration collected for the model, patch site and
storage path, and replay marginal orders in FP32.

For an example of the risk with raw endpoints, in the shifted template
at block 11 the `warm/cold` gap for `journey` over `dinner` was
+0.002158 logits in FP32. Individually rounding the logits changed
the gap to −0.007813. The Tiny threshold was 0.006648 for orders,
so it accepted the incorrect order; the Base-local threshold abstained.

The generalized CPU interpreter reproduces the two published BERT-Tiny
held-out grids exactly at the endpoint-logit level, in both activation
storage modes, under the same single-threaded NumPy setup. The test
suite passes 46 cases, including a capture/resume boundary test. The
Base run verifies pinned weights and uses one implementation and CPU
environment; it is not independent-transformer parity or evidence about
GPU quantization kernels.
