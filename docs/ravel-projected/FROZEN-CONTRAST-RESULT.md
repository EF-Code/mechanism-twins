# Frozen RAVEL donor-contrast basis: no promotion

The rank-8 contrast ran to completion on frozen BF16 TinyLlama. Basis fit
used 24 eligible official-training pairs (8 Country, 8 Language, 8 Continent);
the next 12 prompt-deduplicated train pairs were diagnostic only, disjoint
from fit in both exact base and donor text. No canonical validation/test
file was loaded. The deterministic synthetic known-subspace test recovered
all causal directions with exactly zero isolation leakage; the real test
did not reproduce a comparative advantage.

| Reduced method | Country cause source CE (n=4) | Language recipient CE (n=4) | Continent recipient CE (n=4) | Pooled isolation CE (n=8) |
|---|---:|---:|---:|---:|
| No edit | 5.882545 | 0.343285 | 0.253449 | 0.298367 |
| Frozen contrast | 5.539765 | 0.396517 | 0.534348 | 0.465433 |
| Pooled PCA | 5.295684 | 0.400249 | 0.481832 | 0.441041 |
| Seeded random | 5.799513 | 0.340996 | 0.298667 | 0.319832 |

All active arms applied the same rank and pre-rounding norm for each
pair: 0.25× the true donor displacement (1.426–2.193 in this cohort).
The contrast lowered Country CE relative to no edit in 4/4 pairs but
beat pooled PCA on only 1/4 cause pairs and 3/8 no-op isolation cases.
The mixed group point effects favor pooled PCA over contrast in both
pooled outcomes. On Country pairs, natural projected energy share was
0.141 contrast versus 0.374 pooled PCA and 0.0045 random; dose normalization
prevents that difference from driving cross-arm magnitude. The result did
not meet the predeclared training-stream gate, so no validation was opened.

This is teacher-forced three-token CE, not official RAVEL generation
accuracy. Four cause pairs and eight isolation pairs are exploratory only.
CPU fit feature extraction took 27.0 s and feature fit plus diagnostic
70.5 s, both excluding model initialization. No checkpoint was trained.
See [complete receipt](receipts/frozen-contrast-train.json) for all matched
pair hashes, dose, projection energy and CE.
