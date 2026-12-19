# Original RAVEL Country: three-arm causal-isolation feasibility

This is a plumbing/optimization smoke, not evidence of RAVEL performance or
promotion. Uses [official RAVEL TinyLlama quickstart](https://colab.research.google.com/drive/1dc9KiVGKqwI6Etpf67OUXLey_McFPtQz),
[original code e421fc9](https://github.com/explanare/ravel/tree/e421fc9e132b3613b1d0020f856d539217fb30ca),
and TinyLlama-1.1B-intermediate-step-1431k-3T revision
`59f6f375b26bde864a6ca194a9a3044570490064`, using deterministic BF16 casting
of the public FP32 weight tensors (model.safetensors SHA-256
`37c9d8d6854b0df312f1a5e688ef9d3ff729081f42d37b892fd95a45df12230c`).
The original code's tokenizer, two model invocations, low-rank rotation,
intervention locations, and evaluation/accuracy functions are used.
Training budgets are reduced explicitly, not what was used for the paper.

## Public quickstart inputs

Download the four linked public files from the notebook under `Dataset`
and preserve their names. These are the observed SHA-256 hashes:

| Asset | sha256 |
|---|---|
| tinyllama_city_train.json | 8834d42f01b5140bf30a99c37c23f1e93d2408a28932b9f04268282b9ad9f3e1 |
| tinyllama_city_context_test.json | 20ce3ba3c989d3e80776ee5a0cb0dd6c809e5e2bfb92a732a149fd727866c997 |
| tinyllama_city_entity_test.json | 0bc33c595c6e7fc0506d9792f5a587af81366503b76d6e99434abd9285ac240c |
| tinyllama_city_prompt_to_entity_position.json | d7abd91087075debc010408106e6cca4e7148ad2bde4f76842de523e5b547567 |

The latter context/entity assets mix canonical validation/test keys. Only
keys ending in `-val` are assembled/scored. No official test or leaderboard
scores, no private assets, and no reuse of earlier context-test smoke rows.
The positional mapping and base prompt-attribute map use pinned repo files.
`--prepare-only` assembles split manifests with input-pair digests and no
model load. It checks no exact base/source pair repeats across fits and
validation; the official entity and context validation axes are kept distinct.

## Three arms and checks

Rank 8 in block 14 (entity token), learning rate 1e-4, seed 585. DAS fits
Country source labels. MDAS fits those same labels plus unedited base labels
for Language and Continent. Projected MDAS uses identical MDAS input rows,
fit labels, rank, seed, optimizer and step count, projecting weighted
isolation CE gradients away from a conflicting cause CE gradient. If
aligned, its gradient is exactly the pooled token CE gradient of MDAS.
DAS repeats its two Country examples per step to match examples processed,
rather than seeing isolation rows; the MDAS vs projected MDAS contrast
isolates the projection. The original three-token generation and metric
remain authoritative for outcome counts.

```sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B ravel_projection.py --toy
python -B ravel_projection.py --ravel "$RAVEL" --model "$BF16" --data "$PUBLIC" --out "$OUT" --steps 1 --cap 1 --prepare-only
timeout 145s python -B ravel_projection.py --ravel "$RAVEL" --model "$BF16" --data "$PUBLIC" --out "$OUT" --steps 1 --cap 1
```

Runtime target is Python 3.12.16, torch 2.9.1+cpu, transformers 4.57.6,
datasets 4.4.2, pyvene 0.1.8 and h5py 3.16.0. This port may require ABI
adaptation from the official historical PyVene version; report any
adaptations and failures rather than infer scores. Larger experiments
should preregister fresh splits, matched MDAS, and the formal joint
cause-noninferiority / isolation-superiority gate before any held scoring.
