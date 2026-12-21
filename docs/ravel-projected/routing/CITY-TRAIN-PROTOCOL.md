# Direct city-name training: fixed-budget ablation

Use the pinned RAVEL/TinyLlama assets from [routing](ROUTING-RESULT.md). The 42 previously scored train-file calibration cases are a fixed diagnostic, not a blind test. The deterministic lock allocates 16 Country and 30 non-target training pairs from the official train files. Both city roles are disjoint from the diagnostic and 28-row reserve by exact entity keys. Training entities can repeat within training. Recipient formats are not held out. Do not score the reserve or canonical test sets.

Freeze TinyLlama, edit the layer-14 last entity token, and start all methods from the same rank-eight SVD of training-only donor differences. Each arm uses eight Adam updates, LR 0.008, and the same fixed order. Each batch has two Country rows, four non-target rows and two city-repeat rows. Optimize first-token cross-entropy, weighting Country and non-target groups equally. The city term uses first-token loss for city-repeat training rows only when the unedited model predicts that token correctly. Score greedy three-token factual continuations and greedy name prefixes on the diagnostic. The second city prompt from the previous study was not a useful check because the unedited model failed all of it; this test uses the qualified short format only.

- **MDAS-style rank 8:** direct interchange in the learned orthogonal subspace, no city loss. A matched-budget baseline, not a tuned official result. Its native norm is not matched.
- **Complement:** remove that rank-eight subspace from the donor delta, then rescale to 0.985 times full-swap norm. No city loss.
- **City complement:** same intervention, initialization, dose, and steps as complement, with the city loss added at weight 1. This isolates the objective change.
- **No edit and full swap:** absolute reference controls.

The main comparison is joint target-and-original-city-name success against the otherwise identical complement. Report target, non-target and city-name rates separately. A stronger memorization or copying check is still needed for claims about entity representation.

```sh
python -u city_train.py --ravel "$RAVEL" --data "$PUBLIC" --model "$FP32" \
   --manifest city-train-lock.json --out /tmp/city-train.json --threads 7
python audit_city_train.py /tmp/city-train.json city-train-lock.json protected-receipt.json route-lock.json
```

