# Dry reuse audit: eight distinct official RAVEL batches

Under the fixed seed-585 train order rule, **0/32 exact donor row hits**,
**0/8 all-hit batches**, **0/8 partial hits**, and **8/8 full-batch misses**
occurred at both capacities 16 and 3000. All source hook positions were in
range and unmasked. As preregistered, no second timed model run was started:
this schedule offers no donor-pass savings for the exact row cache.

The audit took the first 16 eligible distinct Country pairs, eight Language
pairs and eight Continent pairs. It shuffled each stratum with NumPy seed
585, then used the original official tokenizer/dataloader for batches of
2+1+1 with pinned Torch seed 585. All 32 pair digests were distinct, no
repeats were injected, and the row-LRU ran from empty. Source position IDs
used the same Transformers Llama preparation API without loading the
TinyLlama weights or executing any neural forward pass. Stub captures
populate the state machine for opportunity counting only. This is a short
natural-order check, not an estimate of complete multi-epoch training.

To replay: `python -B audit_native_row_schedule.py --ravel "$RAVEL"
--model "$BF16" --data "$PUBLIC" --out "$OUT/dry.json"` using the existing
environment. The model directory is read for the tokenizer only.

The earlier deliberately reuse-rich profile verifies correctness and
potential speed during repeated work; leave the cache **off** for this
one-pass schedule. No validation/test assets opened.
