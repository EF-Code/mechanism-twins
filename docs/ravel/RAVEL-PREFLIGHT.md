# RAVEL public preflight: two separate protocols

## MIB causal-variable RAVEL (data and access verified)

- Official source: [MIB b69dabe](https://github.com/aaronmueller/MIB/tree/b69dabe9899251d4a8fe90789afa4d655afc84c7/MIB-causal-variable-track), [CausalAbstraction f9ed677](https://github.com/atticusg/CausalAbstraction/tree/f9ed6777ea5d88bfd88a1488f0903daa50402cc7).
- [Public train/val/test parquet revision 53dc7a4](https://huggingface.co/datasets/mib-bench/ravel/tree/53dc7a4dbe84276567b895d8fb608b3f169b9276). The exact hashes are in `audit_mib_ravel.py`.
- Smallest official MIB RAVEL baseline model: [Gemma-2-2B c5ebcd4](https://huggingface.co/google/gemma-2-2b/tree/c5ebcd40d208330abc697524c919956e692655cf). Anonymous pinned index and shard requests both returned HTTP 401 `GatedRepo`. No authenticated access was used and no MIB model score was produced. The other official baseline is Llama-3.1-8B-Instruct, not GPT-2 or Qwen-0.5B.
- With separately authorized access to the model and isolated upstream dependencies, stage model and public parquet at the pinned revisions above, point the `LMPipeline` model resolution to that local pinned Gemma directory and the benchmark data loader to pinned public parquet. From the causal-variable checkout the official first runtime check is `python baselines/ravel_baselines.py --skip_llama --quick_test --methods full_vector --batch_size 2 --eval_batch_size 2`. Upstream quick selects 10 rows after deterministic dataset shuffle and layer 0, but it still loops over all three target variables and two token positions; it is not sized for a paper result and small subsets can yield empty strata. The upstream baseline only uses `attribute` and `wikipedia` donor conditions. It refilters base/source predictions, then samples target and collateral attribute strata; public raw oracle pair counts are not its eligible denominator.
- Validate the public data independently with `python audit_mib_ravel.py PARQUET_DIR MIB/MIB-causal-variable-track/tasks/RAVEL/ravel_city_entity.json` (PyArrow 26.0.1). Across its three targets, swapping the queried field changes the official city-catalog answer in 908/1,000 attribute-donor cases and 901/1,000 Wikipedia-donor cases. Another 2,000 cases per donor type query a different variable and should retain the base answer. The validation split has 11 base metadata disagreements with the pinned city catalog; 32 attribute donors and 14 Wikipedia donors also disagree on at least one raw field. The upstream parser resolves answer values from the city catalog; use scanner counts based on that catalog, not the raw validation fields.
- Public splits are 100,347 train / 15,950 validation / 1,000 test. Public test entities are disjoint from train but all 529 appear in public validation; all 64 templates are common. For genuinely independent entity selection, do not use overlapping validation entities for hyperparameter selection, or use the original RAVEL distinct entity/context protocols explicitly. Do not reinterpret this diagnostic as disjoint validation/test entities.

## Original RAVEL demo (distinct from MIB RAVEL)

[Original source e421fc9](https://github.com/explanare/ravel/tree/e421fc9e132b3613b1d0020f856d539217fb30ca), [paper](https://aclanthology.org/2024.acl-long.470/), [official notebook](https://colab.research.google.com/drive/1dc9KiVGKqwI6Etpf67OUXLey_McFPtQz). The notebook explicitly uses the ungated [TinyLlama 1.1B checkpoint 59f6f37](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T/tree/59f6f375b26bde864a6ca194a9a3044570490064); this is neither the paper's Llama2-7B experiment nor a MIB model substitution. The demo context split has 37 named prompt-template keys including val/test. The cause target is Country and the five collateral attribute strata are Continent, Latitude, Longitude, Language and Timezone. Use the official sequence scorer on up to three greedy continuation tokens; it checks source/inverse labels for cause and base labels for isolation, then macro-averages isolate and cause. Do not collapse the two metrics by reporting the mean alone.

Public demo notebook/data receipts:

```text
a6c33fc713782273a9ed85f0724d34d8b0649090c45c836b0fc93e83928917ab  demo.ipynb
20ce3ba3c989d3e80776ee5a0cb0dd6c809e5e2bfb92a732a149fd727866c997  context.json
d7abd91087075debc010408106e6cca4e7148ad2bde4f76842de523e5b547567  positions.json
```

- [Public context evaluation JSON](https://drive.google.com/uc?export=download&id=1c8VPfg4dHDwtej31lB9DFEpI31loBBCb); [official intervention positions](https://drive.google.com/uc?export=download&id=1DtAfnSKMRso7RAphjkp3hMjvFw7HcazB).
- The runner expects an assets directory with these two files, the pinned original checkout at `original/`, and pinned HF safetensors, configuration and tokenizer files at `model/`. It uses official `get_dataloader`, `compute_metrics`, and `compute_disentangle_score`, and explicitly documents the local hook implementing a single full residual swap; it does not execute the notebook’s trained pyvene baselines. The no-op path runs the same generation and scoring, without a patch.
- Run `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -B run_tiny_ravel.py ASSETS --output smoke.json` in Python 3.12 with torch 2.9.1+cpu, transformers 4.57.6, datasets 4.4.2, h5py 3.16.0, sentencepiece 0.2.3, and accelerate 1.16.0. Default 12 cases: two deterministic, first eligible distinct-label rows per attribute, all from context test, one lexicographically first eligible template per attribute. No fitting, reranking, private files, or test-set tuning.

### Verified scorer receipt and unverified model generation

The official tokenizer layout, stored intervention positions, per-template
sequence scoring, and macro aggregator executed on all 12 selected rows
using exact label tensors as **synthetic** predictions (no model loaded).
Gold-base-only gave cause 0.00, isolation 1.00. Gold-source-only gave cause
1.00, isolation 0.00. Both average to 0.50, illustrating why reporting that
aggregate alone can conceal the failure. This is a scorer unit control,
not learned behavior or a RAVEL score.

Actual CPU inference was attempted with BF16 model dtype and two CPU
threads, but the shared process was killed after 29.2 s during weight
loading (only ~1.2 GB available on the host when checked); no generation
or genuine model metric was observed. Do not relabel the oracle control as
a model result. To replay the verified oracle, use the command above with
`--oracle-only` (model weights are unnecessary: only tokenizer artifacts
are read). To resume real generation on a fresh Colab GPU, stage the assets
and add `--device cuda` instead; the runner now explicitly requests
safetensors and low-memory loading. CUDA generation has not been exercised.
No downloaded model checksum implies an inference score.

Pinned TinyLlama FP32 safetensors identity:
`9dc1c1a8c6b29e153dea7aaf2ed6c4d242163489add0e7c14c23889745437be4`
(4,400,216,536 bytes); only weights loading was attempted, not any training.
