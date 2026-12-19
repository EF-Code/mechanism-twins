# Per-donor cache packing parity: executable prerequisite

This train-agnostic unit test loads **no real weights or RAVEL rows**. It
creates a random local 4-layer Llama (hidden size 64), native pyvene
0.1.8, and original RAVEL's trainable low-rank intervention. It runs
both CPU FP32 and BF16 at one thread. Two original batches populate eight
unrotated frozen donor positions. Then the same row store assembles:

- a pure permutation;
- a mixed batch with donors coming from both original companion batches;
- duplicated donor rows assigned to separate base rows at different
  positions, amid other companions;
- a smaller-prefix stress case, allowed only by explicit diagnostic opt-in.

Every reuse preserves padded input IDs, mask, logical position IDs, and
physical hook index. Tests use unequal per-base weights and align returned
logit rows by base identity. The ordinary PyVene source path, row-store
scatter, and fresh same-batch native cache replay are measured separately.
First, compare source tensors gathered from original and new batch
layouts; then compare logits and all intervention parameter gradients.
If repacking introduces forward kernel drift, source-tensor differences
detect it before the gather/scatter path; a differing fresh same-batch
control is instead a reason to investigate the native ABI.

Across all eight precision/case combinations, max source, logit and
gradient errors were exactly zero. Deliberately routing cached tensors
to incorrect donor rows produced nonzero max logit deltas in every case.
The strict lookup rejected changed input IDs, masks, logical positions,
physical hooks, padded widths, batch sizes, and model parameter version.
A changed row cannot be manufactured by assigning a new key to a stored
value; a real cache should recompute misses instead.

This is a prerequisite only, not a guarantee for TinyLlama BF16 kernel
paths or proof that source rows can be independently packed in a live
training job. Next, keep the actual optimizer's original shuffled order
and test blinded real mixed companion batches at the target batch size,
same precision/device, and exact padding/masks. Require bitwise source,
logit and gradient parity plus identical greedy IDs and scorer output
before enabling a repacking cache; reserve fallback to the verified
exact ordered-batch mode.

Replay with the pinned Python/torch/Transformers/PyVene environment
described in DONOR-CACHE.md and original RAVEL e421fc9 checkout:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
python -B check_row_donor_cache.py --ravel PATH_TO_ORIGINAL_RAVEL \
  --output row-cache-receipt.json
```
