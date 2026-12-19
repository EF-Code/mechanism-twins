# Twelve-update native MDAS reference: fit improved, generation unchanged

Fixed 12-update rank-8 original-style MDAS reference finished with exit 0.
All 48 fit intervention pair slots used fresh official train rows beyond the
locked prefix. Cache was off. The only model experiment is this baseline,
not a new method.

| Fixed two-example seen Country probe | 0 | 1 | 4 | 8 | 12 updates |
|---|---:|---:|---:|---:|---:|
| Teacher-forced CE | 5.070664 | 5.016891 | 4.946147 | 4.791809 | 4.662880 |

The same original RAVEL scorer collected edited and no-intervention
generations on all six fixed new official entity-validation cases:

| Endpoint | Native no-op | MDAS |
|---|---:|---:|
| Country source cause | 0/2 | 0/2 |
| Language retained | 2/2 | 2/2 |
| Continent retained | 2/2 | 2/2 |
| Overall isolation | 4/4 | 4/4 |

All six generated three-token suffixes were identical. In the raw receipt
the no-op array is already cut to three generated token IDs; the edited
array includes its prompt, so compare its last three IDs. Teacher-forced
fit loss improved 8.04%, but no source switch was demonstrated. This
makes the baseline useful for feasibility and does not establish a method gain.

The score-free cross-audit found no exact pair/prompt/entity overlap
with either earlier RAVEL smoke allocation, and the three recipient
template groups are new. One Continent template format was previously used
only as a donor format, so this is not disjoint template formats in both
roles. No held/leaderboard score obtained.

One CPU thread: 86.842 s total optimizer-step time (median 7.295 s);
104.731 s fit including probes/checkpoints, 127.826 s fit plus validation,
excluding shared model loading. Final local checkpoint was verified with
weights-only load and actual AdamW step count 12; SHA-256
`302a6d396808cc5c803fe10181bee415bce14d275421e948c7bf06ac784f0680`.
The deterministic replay plus exact optimizer traces are published; binary
checkpoints are not committed.

[Fit checkpoint receipt](receipts/mdas-reference-fit-12.json) ·
[Official validation receipt](receipts/mdas-reference-val.json) ·
[Protocol and replay](MDAS-REFERENCE.md).
