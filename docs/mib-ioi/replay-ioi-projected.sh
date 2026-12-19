#!/usr/bin/env bash
set -euo pipefail
: "${MIB:?}" "${MODEL:?}" "${DATA:?}" "${OUT:?}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
heads=('(7,3)' '(7,9)' '(8,6)' '(8,10)')
common=(--code "$MIB" --model-dir "$MODEL" --data "$DATA" --out "$OUT")
run() { "${PYTHON:-python}" -B "$(dirname "$0")/mib_ioi_projected.py" "${common[@]}" "$@"; }
run ioi_learn_linear_params --model gpt2 --eval_batch_size 6 --heads_list "${heads[@]}" --output_file "$OUT/linear.json"
run ioi_baselines --model gpt2 --eval_batch_size 6 --batch_size 6 --heads_list "${heads[@]}" --linear_params "$OUT/linear.json" --run_baselines --methods DAS --skip_output_token --results_dir "$OUT/results" --model_dir "$OUT/models"
