# Original RAVEL training-only learning curve

Prospectively fixed bounded experiment: four optimizer updates in each arm,
one BF16 TinyLlama backbone reused in memory, unchanged rank 8/layer 14,
AdamW 1e-4 and seed 585. Four minibatches each contain two original Country
cause pairs and (for MDAS arms) one Language + one Continent pair. DAS repeats
the two Country pairs to match four examples/step. Projected MDAS and MDAS
share the exact examples, pairing and order. Use original public training
file order and the first available unique valid pairs, no fit from validation.
Measure teacher-forced Country CE on the same first two training examples
before any update, after update 1, and after update 4. This is deliberately a
training-fit probe, not generalization or even an unseen training example.

The `--training-curve` flag never loads either context/entity validation/test
file. It records per-step wall seconds and projection coefficients. Hard
external cap 260 seconds on one CPU thread; no new validation promotion
is part of this experiment.

```sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 260s python -B ravel_projection.py --ravel "$RAVEL" --model "$BF16" \
  --data "$PUBLIC" --out "$OUT" --steps 4 --cap 1 --training-curve
```
