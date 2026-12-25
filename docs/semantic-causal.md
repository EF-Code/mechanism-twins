# Semantic causal audit of learned relational twins

Mechanism Twins previously documented a [numerical identifiability barrier](causal-observability.md). This audit moves to an explicitly specified **semantic** causal model and asks whether observationally compatible learned classifiers possess a faithful internal representation of separate relations. See the [protocol and literature](semantic-causal-protocol.md).

## Design

Each of two objects has a categorical shape and color, six possibilities each. The known semantic variables are the equality relations S and C. Four candidate programs predict S, C, S AND C, or S OR C. They agree whenever S=C, so observations restricted to that subset cannot distinguish the four rules. Natural counterfactuals alter only one object's shape or color, leaving the other three categorical attributes unchanged.

The models are fully connected ReLU networks on 24 one-hot inputs, two hidden layers (48 and 24 units), learned by ordinary supervised fitting. Neither relation bit nor internal routing is supplied. Freeze all weights before probing. The two cohorts use different initialization seeds, 777 training / 259 calibration / 260 held scenes each, stratified across all four relation cells. The second held set contains no first-cohort held or calibration scenes. They share the finite 1,296-scene universe; they are not external datasets. Four program labels across three seeds per cohort yield 24 trained models, plus six untrained random-network controls.

Nine first-cohort models and eight second-cohort models predict all 260 held scenes correctly. Every AND model fails some dual-match cases; one OR model misses three second-cohort examples. These models remain in the evaluation. Natural counterfactual ground truth and model accuracy are checked before making any inference about internal activations.

We compare conventional linear relation probes against a rank-one direction estimated from calibration-only natural counterfactual differences. Both directions are evaluated through fixed, read-only diagnostic projection replacement at each hidden layer. The held donor has the desired relation but, critically, the *opposite value of the other relation*. Whole-donor replay can transfer its answer instead of the intended variable; the matched-other donor cohort is a secondary, easier control. No direction or layer is tuned against held outcomes.

## Main results

Across both cohorts, 2,694 distinct scheduled base/counterfactual/donor/condition tuples are reused across models and layers. The critical opposite-other toggle cohort contains 3,792 model/layer comparisons in the first split and 3,576 in the replication. Half of each group's abstract labels change and half must remain unchanged. Natural input counterfactual agreement is 3,754/3,792 and 3,520/3,576 (99.00%, 98.43%); this is a behavioral upper reference, not a proof of unique internal implementation.

### Opposite-other toggle cases

| Method | First: changed correct / 1,896 | First: unchanged correct / 1,896 | Replication: changed correct / 1,788 | Replication: unchanged correct / 1,788 |
|---|---:|---:|---:|---:|
| No substitution | 32 | 1,896 | 34 | 1,788 |
| Whole donor | 1,494 | 738 | 1,378 | 648 |
| Random rank one | 43 | 1,894 | 44 | 1,786 |
| Conventional ridge probe | 748 | 1,896 | 612 | 1,788 |
| Matched natural difference | 1,351 | 1,606 | 1,352 | 1,599 |
| Probe, at matched-difference magnitude | 1,075 | 1,896 | 988 | 1,784 |
| Matched direction, at probe magnitude | 1,088 | 1,892 | 867 | 1,782 |
| Random direction, at matched magnitude | 121 | 1,890 | 60 | 1,783 |

The matched natural direction detects 71.26% and 75.62% of changed outcomes versus 39.45% and 34.23% for the ordinary probe. However, it preserves only 84.70% and 89.43% of invariants, versus 100% for the probe. Thus higher average intervention agreement does **not** satisfy the prespecified two-objective improvement criterion.

In an explicitly post-pilot control, standardizing edit magnitude substantially changes the comparison. Giving the probe the matched direction's per-pair magnitude lifts its aggregate agreement from 69.73% to 78.35% in the first cohort, above the original matched direction's 77.98%; in replication it lifts 67.11% to 77.52%, below the matched direction's 82.52%. Giving the matched direction the probe magnitude recovers 78.59% and 74.08% overall but sacrifices four and six invariant decisions versus the original probe. Random energy-matched directions remain substantially worse. The signal is not explained by edit magnitude alone, but neither whole projection replacement nor rank-one alignment establishes separate semantic computation. No method dominates on changed and invariant outcomes.

### Sham negative controls

The opposite-other sham donor preserves the *target* relation, so the abstract intervention is the identity. There are 12,480 comparisons in each cohort.

| Method | First correct | Replication correct |
|---|---:|---:|
| No substitution | 12,416 | 12,420 |
| Whole donor | 6,520 | 6,500 |
| Probe | 12,399 | 12,378 |
| Matched natural difference | 10,045 | 10,375 |
| Probe at matched magnitude | 12,058 | 11,962 |
| Matched at probe magnitude | 12,369 | 12,329 |

The raw matched direction makes far more sham errors than the conventional probe. This falsifies the idea that it is a clean relation-specific coordinate. When donor other-relations match the base, whole-donor replay reproduces natural behavioral labels much more easily; the opposite-other control detects that shortcut.

Relation decodability is also insufficient. In the first cohort, the OR networks' calibration-fitted probes decode both relations on held inputs with roughly 94% balanced accuracy (pooling seeds and layers), but the original probe's intervention on the OR models gets only 248/828 actual changed-oracle cases right across both layers. Untrained controls have poor semantic task accuracy and no evidence of faithful internal computation. The full per-seed, per-layer, per-relation tables are in the results.

## Interpretation

This is a behavioral and causal-alignment test on learned, semantically distinct toy classifiers, not a discovery of their unique learned algorithms. It offers a more demanding gate for future interpretation claims: evaluate changed outputs and invariant outputs separately, require sham consistency, use counterfactuals that preserve other semantics, verify task accuracy and compare magnitude-matched controls. In the present controlled setup, the proposed direction reveals sensitivity as well as entanglement. It does not meet frontier-level novelty or reliability.

A better follow-up would seek an identifiable, independently tested **composition** of multiple semantic variables rather than tune a single projection's magnitude, with an external model or task and independent counterfactual labels. The present experiment already demonstrates the risks of choosing a method by a single aggregate agreement score.

## Reproduction

Python 3.12 and NumPy 2.3.5 only. No external model, data, API or GPU required. Each full audit reproduced twice internally and once independently; compressed reports matched byte-for-byte. Existing 11 regression tests passed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python semantic_causal.py --verify-repeat > semantic.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python semantic_causal.py --replication --verify-repeat > replicate.json
gzip -n -9 -c semantic.json > semantic.json.gz
gzip -n -9 -c replicate.json > replicate.json.gz
cmp semantic.json.gz results/semantic_causal.json.gz
cmp replicate.json.gz results/semantic_causal_replication.json.gz
```

Machine-readable evidence: [initial](../results/semantic_causal.json.gz), [replication](../results/semantic_causal_replication.json.gz). Both archives include split indices, frozen weight hashes, all model quality controls, donor tuples, calibration probe scores, edit energy and 240 prespecified model/layer/condition summary rows each.
