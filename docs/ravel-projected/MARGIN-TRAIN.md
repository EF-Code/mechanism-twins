# Matched RAVEL margin training diagnostic

This is a fresh official-training-only comparison, not a claim or
promotion: eight optimizer steps per arm at rank 8/block 14, BF16 frozen
TinyLlama, seed 585, AdamW 1e-4, one CPU thread, no cache. Select from
official train offset 260 (16 Country, 8 Language, 8 Continent unique
admitted pairs). Probe fixed four additional official-train pairs
(two Country, one Language and one Continent) from offset ≥320, with
no exact base/source prompt overlap with fit. No held, official
validation, or test files are loaded.

Native is unchanged MDAS source/base teacher-forced CE. Candidate
replaces the first Country target's CE with the predeclared top-competitor
margin loss, retaining all remaining CE. It also adds first-token
recipient-margin isolation cost relative to the detached native model.
Terms use token-count weighting; one additional frozen no-op iso forward
is included in candidate timings. All training rows and order, rank,
initial state and step count match; this is not compute-neutral. At
step 0/4/8 report target-vs-competitor margin, cause CE, isolation label
margin/CE, and train teacher-forced first-token successes. This is not
official greedy generation accuracy or an isolation noninferiority gate.

```sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 235s python -uB ravel_margin_train.py --ravel "$RAVEL" --model "$BF16" \
   --data "$PUBLIC" --out "$OUT"
```

Each arm writes per-step receipts and atomic intervention/optimizer
checkpoint files at steps 4/8. If interrupted, report the last verified
matched stage only; do not infer the missing arm or score from toy.
