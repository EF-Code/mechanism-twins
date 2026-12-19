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

## Follow-up: one real BF16 same-shape test

The real-model script uses the pinned TinyLlama BF16 derivative, native
PyVene, original RAVEL rank 8/layer 14, and two batches constructed from
public training rows only. Each panel has two Country rows, one Language
row and one Continent row. It fixes 4×48 source geometry, composes new
donor orders across both panels, and holds input/label tensors and
optimization state identical across arms. No optimizer update is made.
One case repeats an existing donor into two different base rows; this
is an engineering control, not an intervention-accuracy observation.
No smaller-batch lookup or miss repacking is enabled.

A conservative candidate row-cache policy is: all keys present ⇒ scatter
cached vectors back into the original shuffled batch order; any miss ⇒
perform a full 4×48 donor capture and refresh the row store. Do not run
a smaller partial batch to fill missing rows, and do not reorder training
to manufacture hits. Both the padding geometry and numerical scope are
part of the key. The manifest's coverage can guide evaluation, but do
not extrapolate the exact-ordered batch benchmark speedup to a row store.

Replay with the existing pinned RAVEL public train/positions files and
derived BF16 checkpoint, under one thread:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
ulimit -v 6900000
timeout --kill-after=5s 160s python -B check_real_row_cache.py \
  --ravel PATH_TO_ORIGINAL_RAVEL --data PUBLIC_TRAIN_DIR \
  --model DERIVED_BF16_DIR --output real-row-cache-receipt.json
```

The pinned real BF16 follow-up completed in 78.146 s on one CPU thread.
In both mixed and duplicate-donor cases, maximum differences versus
native were zero for source representations, logits, intervention
gradients and loss, with zero differences in fresh recapture controls.
Mixed greedy output IDs were identical. This is only evidence for the
two verified 4×48 cases at the precise CPU/precision/site scope; it does
not validate other batch sizes, partial-batch misses, throughput, or an
official result.

## Conservative optional row-cache state machine

`row_donor_lru.py` is an independent helper, default disabled
(`capacity=0`) with a hard cap of 3,000 unique row representations.
That cap is about 11.72 MiB of raw 2,048-wide BF16 activation tensors,
excluding keys/metadata. At capacity overflow, discard least-recently
used rows. Caller passes a pinned or dynamically revalidated frozen
runtime signature (checkpoint ID, layer/site, model tensors/versions,
device, dtype, native backend and eval/autocast state).

- Disabled: return no activations, so the caller uses the unmodified
  native source path.
- All row keys hit: stack the immutable entries in requested row order
  and pass the resulting tensor in a new native PyVene mapping.
- Any miss: capture the entire unchanged padded donor batch in ordinary
  order, verify any already-seen keys against the new tensor, update the
  store, and supply **only the wholly fresh batch values**. Do not mix
  stale/new values on a partial miss, reuse smaller geometries, or
  alter training order.
- Model/runtime/layout change or same-key activation drift: fail closed;
  clear stale state when drift/scope is detected. Change the scope only
  after revalidation and explicitly rebuilding the cache.

`check_row_cache_state.py` runs the same local tiny tests plus true
2-of-4 partial hits in a mixed target batch with each original companion
panel preloaded, for both FP32 and BF16. Each performed exactly one full
4×18 capture, yielded zero native logit/gradient difference, then replayed
4-of-4 hits with no capture. The test also checks the default-disabled
path, deterministic eviction, store non-aliasing, and rejection of an
intentionally drifted same-key activation. No actual-model partial-miss
or production-loop speed measurement is part of this state-machine receipt.
