# Stronger unchanged MDAS: fixed 32-update train-only reference

Native cached-disabled rank-8, layer-14, seed-585 RAVEL MDAS.
Official train order: skip first 160 eligible distinct pairs in each
attribute, then fit 64 Country, 32 Language and 32 Continent (32 batches,
2 Country + 1 each isolation). Same rank, CPU BF16 checkpoint and one
thread; native optimizer and unchanged source/base label objective. A
fixed seen Country training probe at updates 0/1/4/8/12/16/24/32 checks fit.

The prior 12-update checkpoint is optionally diagnosed only on four earlier
seen Country **train** pairs. Compare no-op (identity intervention) to
edited teacher-forced CE, first-token target log-prob/margin/rank/top-1.
No rescore of six prior entity-val cases. Current 32-update run reads no
validation or test data and makes no accuracy claim.

```sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 360s python -uB ravel_mdas_train.py --ravel "$RAVEL" --model "$BF16" \
  --data "$PUBLIC" --out "$OUT" --steps 32 --cap 2 --arm mdas --strong-reference --training-curve
```

Pass `--prior-checkpoint "$STEP12"` for the optional train-only diagnosis.
Atomic local checkpoint files at updates 4/8/12/16/24/32 contain actual
optimizer, trainable orthogonal intervention, exact manifest and Torch CPU
RNG state. To restart mid-run, add `--resume "$CHECKPOINT"`, use a new
output directory and identical data/model flags, and omit the optional
prior diagnosis. Checkpoints are local, not published binaries. Their
hashes and checkpoint read-back can be audited independently.

Twelve score-free reserved entity-val pairs are identified in
`receipts/mdas32-val-reservation.json`. They use two new recipient templates
per attribute and no exact prompt/entity overlap in either role with
training or earlier smoke/validation. Six donor template **formats**
have previously appeared, explicitly marked; do not describe all-role
template-format novelty. The reservation was not scored in this run.
