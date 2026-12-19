# Frozen-donor cache: real integrated RAVEL optimizer parity

The opt-in cache was verified using the actual BF16 TinyLlama rank-8
projected-MDAS training runner, four steps on official public train pairs,
and one CPU thread in a single model process. The schedule was [batch 0,
same ordered batch 0, batch 1, batch 2] for both runs; only step 2 was a
hit. Validation and test files were not loaded.

All four steps matched exactly in full logit, gradient, and post-AdamW
trainable parameter byte hashes; loss, projection coefficient, and the
fixed native training-probe CE also matched. The native tiny-model test
separately verified zero logit/gradient delta under repeat and reordered
input, and rejection after in-place model mutation. Ordinary behavior is
the default; the cache stays training-only.

| Measurement | Ordinary | Cache enabled |
|---|---:|---:|
| Four optimizer steps, misses included | 37.004 s | 33.613 s |
| Whole arm, including the same native probes | 46.037 s | 43.053 s |
| Step 2, repeated batch | 9.098 s | 6.347 s |
| Steps 3 and 4, each a miss | 18.772 s | 18.268 s |

This was a single pass in native-then-cache order, so small miss differences
could be system noise. The observed whole-arm reduction was **6.48%**,
optimizer-step reduction **9.16%**, and repeat-hit step ratio **1.43×**.
Miss captures cost 2.089–2.348 s each within the cached timings; the one
hit lookup took 0.002 s. Do not extrapolate a speed improvement to
mostly unique donor batches, other hardware, or evaluation. No model
quality claim follows from exact parity.

[Ordinary receipt](receipts/cache-profile-ordinary.json) ·
[Cached receipt](receipts/cache-profile-cached.json) · [Replay](DONOR-CACHE.md).
