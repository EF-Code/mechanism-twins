# Blinded discrimination with matched decoys

Can a small number of activation interventions distinguish six hypotheses that agree on every ordinary input? This experiment builds on the rotated-activation fixture in [Blinded target experiments](blinded-interventions.md), but changes the endpoint from effect prediction to identification of a hidden generating hypothesis.

## Protocol

Each trial constructs six deterministic readouts over six latent coordinates. Two coordinates ordinarily carry copies of a common signal: the rule and its proxy. Each candidate adds a different linear combination of two terms proportional to the contrast between these copies. The added terms vanish when the copies agree, so the ordinary logits are exactly equal, not merely close. The six candidate angles form three pairs, with only 0.08 radians between pair members. A common phase shift and a fresh slot permutation prevent fixed identifiers from predicting the answer. One candidate is chosen uniformly as the hidden target.

An intervention patches one or two randomly chosen coordinates with values from an independent donor, after an independently drawn orthogonal rotation. All policies start from the same pool of 192 possible patches. The scorer gets predicted candidate responses and measured target responses for selected patches, but not the rotation, chosen slot, or family label. Measured effects include Gaussian noise (standard deviation 0.12 logits). Query effects are generated from a separate random stream after rankings are frozen and are scored without added measurement noise.

Compare uniform random acquisition with acquisition that greedily maximizes the sum of logarithmic gains in accumulated pairwise squared signature separation. Neither policy sees the target's responses during acquisition. Both use the same least-squares ranking rule. A sign-only ranking control uses the same selected patches but discards effect magnitudes. Ties receive fractional credit. Zero interventions give exactly 1/6 expected exact accuracy.

The gated interaction family tests a shift in the response function: distinct nonlinear interaction terms are enabled on opposite sides of a random context coordinate. It is withheld from fitting or family-specific tuning. All three families use the same acquisition, score, budgets, and noise model; no predictor is trained. Candidate signatures for the gated family are still supplied at inference, so this is generalization of a selection rule, not discovery of an unseen family from scratch.

## Results

Two independent roots, each with 300 independently simulated targets per family. Each target has 128 fresh query patches. Brackets are percentile bootstrap intervals over targets, paired for the active-versus-random contrast, conditional on the fixed family. These are descriptive intervals, not simultaneous coverage claims.

| Family | Random exact, four patches | Active exact, four patches | Active minus random, percentage points (95% interval) |
|---|---:|---:|---:|
| Direct | 62.7% / 49.0% | 72.0% / 76.7% | +9.3 [2.0, 16.7] / +27.7 [20.0, 35.3] |
| Context-modulated | 48.0% / 49.7% | 63.7% / 71.7% | +15.7 [8.7, 22.7] / +22.0 [14.7, 29.3] |
| Gated interaction (withheld) | 36.3% / 39.7% | 66.3% / 67.7% | +30.0 [22.3, 37.3] / +28.0 [20.3, 35.3] |

With four active patches, the correct decoy *pair* was retrieved on all tested targets, while exact retrieval ranged from 63.7% to 76.7%. On the gated family, sign-only exact retrieval was 40.6% / 42.9%. This separates coarse discrimination from resolving near-neighbor mechanisms and shows the value of keeping effect magnitudes. At 32 active patches, exact retrieval on that family was 75.0% / 77.3%, versus 61.7% / 64.3% for random acquisition. Four-patch fresh-query MAE fell to 0.0026 / 0.0027 logits from 0.0435 / 0.0387 with random acquisition, even though about a third of the exact identifications were wrong. Low forecast error therefore did not imply exact recovery.

## Missing-candidate control

A forced ranking can look plausible when no candidate is correct. For the active least-squares policy, add a reject option: if the best residual sum of squares is significant at 5% under the known noise distribution, reject all six. This is conservative for a true listed candidate under independent Gaussian measurement noise. At four patches on the gated family, the test rejected 98.7% / 97.7% of targets 0.60 radians from the nearest candidate, but only 11.0% / 13.3% of targets 0.09 radians away. False rejection of listed targets was 2.7% / 3.7%. The near-absent case is unresolved; the procedure cannot reliably tell a close decoy from a missing hypothesis. Real use would also need to estimate noise, account for hypothesis prediction error, and validate the test under those conditions.

The [near-miss follow-up](near-absence.md) separates conditional calibration from a statistic targeted at candidate variation and tests the limits under noise misspecification.

## Scope and reproduction

This benchmark checks discrimination and abstention for specified hypotheses with known response signatures. It does not recover an internal algorithm of a trained transformer, measure the cost of producing candidate predictions, or prove identification outside the tested families. A stronger next test is to generate imperfect candidate signatures from restricted information on frozen trained checkpoints and measure whether the acquisition and abstention gains survive.

With Python 3.10+ and NumPy:

```sh
python -m unittest -v test_blind_discrimination
python blind_discrimination.py --root 51907 --output run-51907.json
python blind_discrimination.py --root 60271 --output run-60271.json
```

Machine-readable results: [51907](../results/blind_discrimination_51907.json) and [60271](../results/blind_discrimination_60271.json).

