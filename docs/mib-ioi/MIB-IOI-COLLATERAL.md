# Prospective collateral-sensitive DAS pilot on MIB GPT-2 IOI

This is a reduced, single-seed experiment on position interchange, not a reproduction
of the published full benchmark, a leaderboard submission, or a test of AMH's
broader claims. Upstream source, model, packages, and data hashes are pinned in
[the baseline recipe](https://github.com/EF-Code/mechanism-twins/tree/fdc6612b0aef028da7092f98768e7eca00413821/docs/mib-ioi).

## Locked protocol

- Official public training rows 0–23 (fit), 24–35 (calibration), and public
  test rows 10–29 if a candidate qualifies. Intervals refer to zero-based source
  row indices, before upstream eligibility filtering. Public test 0–9, used in
  the baseline smoke, is excluded. No private split.
- Fit the causal model's target with all four official training conditions.
  Use the official position, token, and joint pair-case conditions for DAS,
  calibration, and held evaluation. A frozen no-intervention model determines
  eligibility via MIB's original filter. Abort on exact base-prompt overlap
  between sampled splits.
- All interventions have the same four heads, (7,3), (7,9), (8,6), (8,10),
  all-position hooks, rank 32 per head, training order/data, FP32 GPT-2, batch
  size six, optimizer, two epochs, and seed 585. The target-only arm uses the
  unchanged official training objective; the intervention and official
  per-condition scorer are unchanged across arms.
- A variant adds weight λ times per-row non-name mean squared logit movement
  against the frozen unedited same prompt, with additive logit shift removed.
  Exclude leading-space and non-leading-space first token IDs for all three
  recorded names. The training loss uses forward logits for both arms of
  this comparison; evaluation uses one-token generation scores consistently
  for edited and unedited. The nuisance endpoint measures displacement, not
  whether unrelated semantic abilities survived.
- Fit λ=0, 0.25, and 1 independently. Among nonzero λ with case-weighted
  official MSE at most 1.05× its matched target-only comparator and strictly
  lower nuisance, choose lowest nuisance (ties choose smaller λ). Write
  the calibration scores and selection before loading the held cases.
  If neither qualifies, do not evaluate held results.
- Report each condition's MSE, centered nuisance, and admitted sample count
  for each evaluated arm, plus matched pooled changes. The same underlying
  prompt can appear in multiple conditions; the analysis resamples prompt
  clusters, not pair-cases. This pilot is too small for a frontier claim.

## Replay

Set up the pinned benchmark checkout, model and data per the baseline recipe.
From any checkout containing this runner, set `SCRIPT` to its absolute path
and the three asset variables to those directories. Use a fresh output path.

```sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
heads=('(7,3)' '(7,9)' '(8,6)' '(8,10)')
common=(--code "$MIB" --model-dir "$MODEL" --data "$DATA" --out "$OUT")
python -B "$SCRIPT" "${common[@]}" ioi_learn_linear_params \
  --model gpt2 --eval_batch_size 6 --heads_list "${heads[@]}" --output_file "$OUT/linear.json"
python -B "$SCRIPT" "${common[@]}" ioi_baselines \
  --model gpt2 --eval_batch_size 6 --batch_size 6 --heads_list "${heads[@]}" \
  --linear_params "$OUT/linear.json" --run_baselines --methods DAS --skip_output_token \
  --results_dir "$OUT/results" --model_dir "$OUT/models"
```

The first invocation fits the upstream causal target with only the training
labels. Its compatibility loader exposes calibration as the virtual test
split, so even upstream preliminary filtering cannot open the actual test
file until the second invocation's calibration lock. The next invocation
emits `cal-lock.json`, model weights for replay, and, only if eligible,
`held.json` containing the official per-row case losses and nuisance.
Run `python summarize_mib_ioi.py "$OUT/held.json"` to reproduce paired summaries (5,000 percentile bootstrap draws over base-prompt clusters).
The prior ten-row quick run used two heads and a quick-mode restricted
linear target, so its MSE is not the matched comparator for this pilot.
