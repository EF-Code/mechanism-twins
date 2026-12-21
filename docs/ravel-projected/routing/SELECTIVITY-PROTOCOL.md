# Cross-fitted nuisance projection on RAVEL

This is a diagnostic on the already-scored 42-pair public train-file calibration panel from residual routing. The 28-pair reserve and canonical evaluation files are not scored. The panel is split into three folds by recipient prompt format within each attribute. Both entities are already disjoint across pairs. Donor prompt formats are not held out by construction.

At the last entity token at layer 14, fit an eight-dimensional nuisance basis to normalized gradients of the log probability of the first correct recipient-answer token on the 20 non-Country rows from the other two folds. Freeze the model; the only computation fitted is an SVD. Subtract the donor-minus-recipient delta's projection onto that basis. The candidate never sees the held recipient's answer as an input at edit time.

Compare against no edit, exact full swap, the original delta shrunk to the projected delta's norm, and a seeded rank-eight random null projection scaled to that same norm per pair. Report the removed component at its natural norm separately; it is not a dose-matched arm. A successful null projection must beat both matched controls on the joint target/non-target tradeoff to support a larger experiment, not just beat the full swap on isolation. Nulling first-token gradients is only a local approximation, not a guarantee about greedy sequences or proof of feature localization. No scores from these 42 rows count as independent confirmation.

Use the pinned checkpoint, original scorer and assets in [ROUTING-RESULT.md](ROUTING-RESULT.md). From this directory:

```sh
python -u selectivity_probe.py --ravel "$RAVEL" --data "$PUBLIC" --model "$FP32" \
  --manifest route-lock.json --out /tmp/selectivity.json --threads 7 --batch 7
python audit_selectivity.py /tmp/selectivity.json route-receipt-fp32.json route-lock.json
```

Tuned MDAS, city identity checks and independent entity/format splits are reserved for a follow-up, not implied by this test. See [GATE.md](GATE.md).
