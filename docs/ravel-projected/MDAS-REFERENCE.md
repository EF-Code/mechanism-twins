# Bounded official-style MDAS learnability reference

This is an unmodified MDAS-style summed source/base label objective, not
a proposed new method. Use original RAVEL City and pinned BF16
TinyLlama CPU runtime, block 14, rank 8, seed 585, AdamW 1e-4 with zero
weight decay, and **12 updates** at batch 4. Every batch has two Country
source-label cases and one Language plus one Continent base-label case.
This is not the full original six-attribute run. No cache.

The source is the pinned official train file. Per attribute skip the first
96 unique eligible pairs before selecting 24 Country, 12 Language and
12 Continent pairs in source order. Use original tokenizer/dataloader shuffle
within the microbatch, no training on validation. The fixed first two seen
Country examples are a fit probe before/after update 1, 4, 8 and 12. Save
timings, exact trace and local optimizer/intervention checkpoint guards.

Freeze six new official **entity-validation** pairs, two per attribute, before
training. Remove the three entity template groups scored in the previous
validation smoke. Reject exact base/source prompt and entity overlap with
all 48 fit cases or earlier same-axis smoke rows and between diagnostic
pairs. Do not use any entity-test or context-test result. Save original
model greedy generation and edited generation on the same prompt through
the original scorer. Country cause uses the donor's target, and Language
and Continent isolation use recipient labels. Separate exact success counts;
these tiny cells cannot promote a method or justify a scientific claim.

```sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 320s python -uB ravel_reference.py --ravel "$RAVEL" --model "$BF16" \
 --data "$PUBLIC" --out "$OUT" --steps 12 --cap 2 --arm mdas --reference-mode
```

Use `--prepare-only` to produce a score-free manifest in a different
output directory. In addition to pinned train and position assets, use
the official TinyLlama entity archive and `previous-ravel-smoke.json`
from the [prior official validation receipt](https://github.com/EF-Code/mechanism-twins/blob/ffa608b72cab5db402758e70595e5a83c3447826/docs/ravel-projected/receipts/unbatched-das.json).
