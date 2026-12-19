# Frozen RAVEL donor-contrast subspace (training-stream diagnostic)

Use the pinned [RAVEL environment and public TinyLlama](README.md), layer
14 and the official entity-token site. Country causal source cases are
positives; Language and Continent match-recipient cases are isolation negatives.
Use original train file ordering, by attribute: first eight qualifying pairs
per group to fit, next four to diagnose. Reject duplicate exact base or
source prompts (even across role/attribute), equal-label pairs, and missing
official sites before fitting. This diagnostic partition is not canonical
public validation or held test and neither is loaded.

For each pair calculate the frozen donor-minus-recipient block vector.
Use normalized rows to form the Country minus equally weighted
Language/Continent uncentered second-moment difference, choosing its top
eight eigenvectors in the thin row span. Controls use equal rank:
top eight of the pooled normalized second moment and seed-585 isotropic
orthonormal random. Inject each direction with per-example pre-rounding
norm exactly 0.25 of natural donor displacement, and report raw projection
energy alongside. A no-op anchor has zero displacement. Evaluate the
Country source label and Language/Continent recipient label with mean
teacher-forced next-token CE over each example's first three label tokens,
using official preprocessing; this is **not** official generation accuracy.

A relevant training-stream signal needs lower cause CE versus both matched
geometry controls without a higher pooled isolation CE, and improvement
over the no-op anchor in causal CE. No opening validation based on
energy-only separation. This tiny experiment cannot establish performance.

```sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B ravel_contrast_basis.py --toy
timeout 170s python -B ravel_contrast_basis.py --ravel "$RAVEL" --model "$BF16" \
 --train "$PUBLIC/tinyllama_city_train.json" \
 --positions "$PUBLIC/tinyllama_city_prompt_to_entity_position.json" --out "$OUT/contrast.json"
```
