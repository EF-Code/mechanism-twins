# Optional exact row donor cache in the RAVEL training runner
Disabled by default; `--row-cache-capacity 16` opts in (4–3000 allowed).
Requires pinned TinyLlama BF16 CPU, one thread, batch 4×48, unchanged
block/site/parameter and buffer identity/precision/version, checked PyVene,
Transformers and Torch runtime, and no autocast. Input token IDs, mask,
position IDs and hook position are exact row identity. Duplicate donors
are scattered into the original batch order. A partial miss recaptures
the original full batch at full geometry and passes only the fresh
batch representation. This deliberately avoids partial repacking,
cross-batch-size reuse, or alternate shuffling in normal training.
The original evaluation path is unchanged and never uses row caching.

The row-cache state implementation is cloned from [independently audited
module c3cb100](https://github.com/EF-Code/mechanism-twins/blob/c3cb100e05b649dc0b9b0be32a66197412347ca9/docs/ravel/row_donor_lru.py).
The use of a fresh PyVene mapping is mandatory. A version/shape/site
mismatch or same-key representation divergence aborts instead of silently
continuing with stale values.

Run the engineering-only four-step profile through the actual rank-8
projected-MDAS training loop:
```sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 210s python -uB ravel_projection.py --ravel "$RAVEL" --model "$BF16" \
    --data "$PUBLIC" --out "$OUT" --steps 4 --cap 1 --training-curve --row-cache-profile
```
The engineered sequence has a cold miss, exact repeat all-hit, reorder
plus duplicated example all-hit, and partial miss with exactly two cached
rows. All rows remain internally valid official training pairs; the paired
native and row-cache sequence is identical, not representative scientific
training order. Each optimizer step verifies exact complete logit, gradient,
and post-update parameter hashes and loss; native probes are checked too.
Per-step times include capture and cache checks. No official val/test files
are loaded in this profile.
