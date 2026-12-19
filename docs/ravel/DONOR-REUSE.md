# Expected donor reuse under ordinary RAVEL shuffling

This is a **train-only manifest simulation**, not a model run, causal score,
or reconstruction of any unlogged training order. It follows the original
[RAVEL e421fc9](https://github.com/explanare/ravel/tree/e421fc9e132b3613b1d0020f856d539217fb30ca)
demo's shuffle and label/location eligibility rule, the trainer's per-task
without-replacement sampling, and the official DataLoader's
`shuffle=True, drop_last=True` policy. We fixed independent Python/NumPy/torch
seeds 585, 586, 587 to compare cache policies on exactly the same sampled
rows and ordered batches. The notebook itself does not guarantee these
seeds or identical prior RNG consumption. Models and optimizer were not
loaded. Only the public TinyLlama train JSON and prompt-position JSON were
read; no validation or test files were touched.

The tested configurations include small two-arm DAS and multitask MDAS
budgets, and the demo's 20,000 cause / 4,000 per collateral attribute
quota (19,056 eligible Country rows, plus five times 4,000), batch size
16, three epochs. Use existing [official tokenizer pin](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T/tree/59f6f375b26bde864a6ca194a9a3044570490064). Exact SHA-256
checks for data, positions and tokenizer are in the replay script.

## Key and observed collisions

Within a fixed model/layer/dtype/kernel scope, the exact ordered-batch key
contains every donor row's left-padded/truncated input IDs and attention
mask at length 48, HF logical position IDs (cumulative mask minus one;
masked positions set to one), and the absolute physical intervention
position. Batch length and row order are inherent in the tuple. Each
intervention position was asserted to be unmasked. This mirrors the
existing native cache key; a text match alone is not sufficient. Per-row
analysis preserves the same four fields but drops row order and companions
to estimate an **optimistic** reusable donor upper bound, not a current
implementation guarantee.

Across all tested budgets and seeds, no same-text donor acquired two
different physical hook positions and no distinct source text collapsed
to the same exact padded key. These are observations of this manifest,
not invariants we require of later data. The result stays keyed by actual
position and padded tensors.

## Results

**Zero ordered-batch hits in 25,767 requests** across all six budgets,
three seeds, and three epochs. An unbounded ordered-batch cache also
had zero hits. Ordinary reshuffling destroys the exact ordered key even
when the individual donors are familiar:

| Config (cause / each collateral) | Rows | Batch | First-epoch per-row hits, unlimited, before batch | First-epoch all rows already available |
|---|---:|---:|---:|---:|
| DAS 128 / 0 | 128 | 4 | 11.72–14.06% | 0% |
| DAS 512 / 0 | 512 | 16 | 33.01–33.20% | 0% |
| MDAS 64 / 16 | 144 | 4 | 3.47–6.25% | 0% |
| MDAS 512 / 128 | 1,152 | 16 | 28.21–30.38% | 0% |
| MDAS 2,000 / 400 | 4,000 | 16 | 59.52–60.12% | 0.40–2.00% |
| MDAS demo 20,000 / 4,000 | 39,056 | 16 | 93.35–93.36% | 65.22–65.59% |

At demo scale there were 2,583–2,590 exact donor rows per seed. With an
unlimited deduplicated row cache, all rows would be already present in
epochs 2–3 because each sampled row was seen in epoch 1. Restricting the
hypothetical row LRU to 8 batches' worth of rows produced only **9.95%**
row hits across all demo-scale epochs. Materializing the full row cache
would take about **10.1 MiB** for raw 2,048-dimensional BF16 hidden
vectors, excluding keys and bookkeeping. These are *potentially avoided
row computations*, not measured time saved: a single missed row in an
unpacked batch can trigger a complete source forward.

## What to use for the next run

1. Do not enable an 8-batch LRU expecting speedup in ordinary shuffled
   training, and do not sort or group the optimizer stream just to
   manufacture hits. Previously, a deliberately mixed short run had
   one exact hit and three misses with ~6.5% observed wall improvement;
   its repeated batch is not representative of the sampled workloads
   here. Verified real fixed-batch timing was ~1.58x on a warm hit, with
   setup amortizing on second use; that gain cannot be projected to zero
   hits.
2. **Already parity-supported route:** reuse exact *ordered* donor
   tensors for intentionally matched MDAS/projected arms when their
   predeclared sampler orders, dtype, checkpoint, pad/layout, hook,
   device and kernel path are identical. Preserve each epoch's shuffled
   ordering; reuse captures across arms rather than sorting training
   rows. A persistent batch store can be useful here (demo 3-epoch
   activations ~458 MiB raw at batch16), unlike LRU8 across long arms.
   Validate replay identities and measure cache-fill/probe separately
   from training wall time. Cross-arm method timing should charge or
   amortize capture uniformly, not give one arm free cached work.
3. **Higher-potential unverified route:** pre-gather or memoize exact
   per-row donors, scatter them back into the unmodified original batch
   order, and perform matched BF16 cached/uncached checks across changed
   companion rows, permutations and padded layout before use. Test
   logits, intervention gradients, greedy IDs, and official scorer.
   Batch composition/shape can change finite-precision kernels even if
   the transformer is mathematical rowwise; today's batch parity does
   not transfer automatically. If any important mismatch occurs,
   retain exact ordered batch mode.

Run with Torch 2.9.1+cpu, Transformers 4.57.6 and the exact public files:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 python -B audit_donor_reuse.py \
  --data PUBLIC_TRAIN_DIR --tokenizer PINNED_TOKENIZER_DIR \
  --output donor-reuse-receipt.json
```
