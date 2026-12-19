# External MIB causal-variable IOI smoke test

This is a reproducibility preflight on the first 10 rows of each official
public IOI train/test file, not a full MIB result, intervention benchmark
claim, private leaderboard run, or measure of Mechanism Twins.

## Pin map

- MIB source: https://github.com/aaronmueller/MIB/tree/b69dabe9899251d4a8fe90789afa4d655afc84c7/MIB-causal-variable-track
- CausalAbstraction submodule: https://github.com/atticusg/CausalAbstraction/tree/f9ed6777ea5d88bfd88a1488f0903daa50402cc7
- IOI public data: https://huggingface.co/datasets/mib-bench/ioi/tree/e5f3468f3af4c0883be35cd3bced8c711c95d286
- GPT-2 Small: https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e
- Paper: https://proceedings.mlr.press/v267/mueller25a.html
- Published GPT-2 IOI comparator: Table 3f reports position/token MSE
  1.93/2.19 for DAS and 2.26/2.67 for full vector (lower is better).
  Unlike several other MIB tasks, this endpoint is **squared error on
  the causal model’s target IO-minus-subject logit difference**, not IIA.

```text
2ee41861d725eee2b71da3846872d5e5ea29d9d8c9aa3a8954f8430584b2f243  train.json
030354654ea1b0b0147eb07f427be0f1ac71beed63a784a76d1581f52e722ebc  test.json
248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707  model.safetensors
0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4  config.json
8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6  tokenizer.json
5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f  tokenizer_config.json
```

## Verified eligibility

The official IOI loader, causal model, FP32 step pipeline, FilterExperiment
and substring checker kept 10/10 position cases, 9/10 token cases, and 9/10
joint cases. These are 28/30 pair-case checks from 10 public base rows,
not 30 independent examples. The filter requires an unmodified GPT-2 to
predict the prescribed answer on base and counterfactual separately.
This is **not** a trained or intervened result and cannot be compared with
Table 3f.

The first 10 train rows and first 10 test rows are drawn separately from
the official public files. The runner replaces only benchmark asset
resolution, not the model, scorer, or optimizer. The assembler never
fetches the private split.

## Replay

Use Python 3.12. In a disposable environment, install PyTorch
`2.9.1+cpu` from the PyTorch CPU wheel index, then
`transformers==4.57.6 datasets==4.4.2 pyvene==0.1.8
tensorboard==2.22.0 scikit-learn==1.10.0 matplotlib==3.11.2
seaborn==0.13.2` together to keep the compatibility pins. The run used
NumPy 2.5.5, pandas 3.1.2 and accelerate 1.16.0. Check out the MIB commit,
initialize only the stated CausalAbstraction submodule, and download the
six pinned files above into separate model and data directories. No GPU
or provider key is needed.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
python -B preflight.py --code "$MIB" --model "$MODEL" --test "$DATA/test.json"
python -B run_public.py --code "$MIB" --model-dir "$MODEL" --data "$DATA" \
  ioi_learn_linear_params --model gpt2 --quick_test --eval_batch_size 5 \
  --output_file linear.json
python -B run_public.py --code "$MIB" --model-dir "$MODEL" --data "$DATA" \
  ioi_baselines --model gpt2 --quick_test --eval_batch_size 5 --batch_size 5 \
  --linear_params linear.json --run_baselines --methods full_vector DAS \
  --skip_output_token
```

In quick mode, linear-target fitting uses one head (7,3) with only
`_train` outcomes; the second invocation limits its default head list
to (7,3) and (7,9). Quick fitting keeps only same-input and
position-only training conditions; their token covariate is constant,
so the observed token coefficient is zero. The paper used four identified
S-inhibition heads and a larger supervised fit. Even an official quick-test MSE is therefore
not a direct comparison to the published score.

## Official quick position intervention results

Both stock entry points exited 0 on two CPU threads. Target fitting completed
at 09:05:40 UTC and the joint control baseline ended at 09:06:49 UTC
(69 s after target-fit output, including warm-up and filtering). The
position-only baseline used 24 eligible training pair-cases over two
DAS epochs, and three public test conditions with 10/9/9 admitted cases.
The upstream scorer averages one squared error per case within each
condition. The table preserves its per-condition means.

| Public test counterfactual | n | Full vector MSE | DAS MSE |
|---|---:|---:|---:|
| Position only | 10 | 3.578987 | 1.863915 |
| Token only | 9 | 6.955254 | 2.375873 |
| Joint | 9 | 2.925933 | 1.751381 |
| Case-weighted (derived) | 28 | 4.454305 | 1.992301 |
| Condition-weighted (derived) | 3 conditions | 4.486725 | 1.997056 |

Quick linear fit: bias 3.05165710449, position coefficient 0.41140747070,
token coefficient 0, in-sample R² 0.04244458824 over 16 cases. Models and
data were fixed, but no random seed was imposed on the upstream quick
run, so repeat DAS training need not be numerically identical. No method
was selected on these outcomes and no private split was requested.
The result confirms the controls can run on the same public subset; its
different target fit, head count, samples and initialization preclude a
Table 3f reproduction or any frontier claim.

## Bounded next step and CPU budget

The official public train/test files contain 10,000/1,000 rows. To exercise
all four target-fit train conditions without the quick-mode rank
limitation, add `--take 128 --seed 585` **before** the runner's entry name,
omit upstream `--quick_test`, and specify all four predeclared heads
`--heads_list '(7,3)' '(7,9)' '(8,6)' '(8,10)'` on both entry points.
Write results separately from the smoke artifacts. This is a planned
128-row pilot, not an observed metric. Use dev/validation for tuning and
do not tune from the displayed public test cases. Keep model, data,
featurizer rank, fit samples, condition weighting and positional hooks
identical when comparing Mechanism Twins with official DAS.

At batch 5, measured model filtering takes ~1.5–2.2 s/batch,
intervention eval ~1.0–1.6 s/batch, DAS training ~1.2–1.35 s/batch with
two selected heads. A full pass has ~8,800 filter batches each time,
up to 8,000 batches for four-condition target fitting; DAS has up to
24,000 batches across two variables at two epochs, or ~19,200 if 80%
pass, plus ~2,400 final evaluation batches across two methods/variables.
Two filter passes, training and evaluation therefore suggest roughly
16–23 CPU hours at these tiny-batch rates, before any additional
four-head or larger-sequence costs. This is an engineering estimate, not
a full-run measurement or a claim that the paper used that schedule.
Do not start the unbounded CPU run; re-profile a bounded pilot at a
larger batch size or move the actual baseline to controlled GPU compute.
