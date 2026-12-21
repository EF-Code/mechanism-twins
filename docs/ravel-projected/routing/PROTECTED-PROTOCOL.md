# Protecting the target during nuisance suppression

Fixed follow-up to [the nuisance null result](SELECTIVITY-RESULT.md). Same previously scored 42 train-file rows and three recipient-format folds. In each fold fit using 20 other-fold nuisance rows and eight other-fold Country rows. No canonical test or reserve scoring.

Learn the four leading directions of the normalized gradients of first-token donor-over-recipient log probability on Country prompts. If first tokens agree, use donor log probability instead. The gradients are computed at the clean recipient state. Before the rank-eight nuisance SVD, remove the four protected directions from the nuisance gradients. A raw edit along the resulting nuisance complement preserves the dot product with all four protected directions by construction; the step-size rescale can still change those components, and actual output preservation is empirical.

Controls: no edit, full donor residual replacement, the original rank-eight null, and removing only half the ordinary null component. Full swap is a positive control at its natural dose. Ordinary null, protected null, and half null share a per-pair final edit norm. A useful result must separate protected selection from simply removing less. No input-dependent parameter fitting on the scoring fold.

For an additional diagnostic, build two fixed city-repeat prompts for every Country pair and apply the edits at the last city-name token. Measure recipient- and donor-name prefix matches for all 24 prompts, including retention on the subset that copies the right city without an edit. These are prompted name-repeat checks, not established measures of entity identity or evidence that the factual recall mechanism stayed intact. No city-repeat output is used to fit or tune the edits.

```sh
python -u protected_probe.py --ravel "$RAVEL" --data "$PUBLIC" --model "$FP32" \
  --manifest route-lock.json --out /tmp/protected.json --threads 7 --batch 7
python audit_protected.py /tmp/protected.json selectivity-receipt.json route-lock.json
```

The pinned weights, assets and runtime are documented in [the routing result](ROUTING-RESULT.md). This test is diagnostic, not a substitute for tuned MDAS or independent holdouts.
