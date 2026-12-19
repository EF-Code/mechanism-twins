# Next decision: target margin and an isolation gate (toy verified only)

The 12-update train diagnosis moved intended Country first-token log-prob by
+0.909 nat and target-vs-top margin by +1.031 logits, but remained −9.758
logits on average (0/4 greedy first targets). At 32 updates the fixed
baseline still changed 0/4 Country validation suffixes and lost one
Language recipient result. Improving teacher-forced CE and causing a
greedy switch are different endpoints. Do not scale that exact run
blindly or revisit either scored validation set.

## Proposed next comparison, not benchmark evidence

Keep rank, hook layer, checkpoint, native/candidate optimizer steps, row
order and seed matched to ordinary MDAS. Freeze a new public train
allocation and a disjoint calibration/assessment split with exact prompt
and entity holdout before any model scoring. On Country fit labels,
replace the first valid token's teacher-forced CE with
`softplus((0.25 - margin) / 1) * 1` where margin is the float32 target logit
minus the largest other logit, keeping CE on remaining valid label tokens.
Padding is not a label. On Language and Continent fit labels, add the
squared hinge of deterioration in the official recipient first-token
margin below its detached no-op margin minus 0.25 logits. Do not optimize
on calibration or prior-reported outcomes. Report extra wall time for
the native no-op forwards; equally many optimization steps do not mean
equal compute.

A candidate advances only if in calibration its source-cause sequence
success improves over matched MDAS and the one-sided paired prompt/entity
cluster 95% upper confidence bound on loss of isolation success is ≤5
percentage points. Require both adequate fresh cluster counts and the
independent isolation noninferiority gate; do not open held data if there
are too few clusters or controls do not learn enough to discriminate.
Where feasible require the one-sided lower bound for cause improvement
to exceed 0 instead of advancing a single noisy point estimate.
Score actual three-token generations; report target margin as a
diagnostic, not a substitute. Bring the unchanged official scorer and
unchanged no-op comparator to a future fixed held read, once and only
after a qualifying lock.

## Verified toy mechanics

`python -B margin_objective_toy.py` passed. Toy target margin moved
−3.000→+1.594 logits and dummy isolation recipient margin −0.800→+1.750.
The exact gradient signs favor intended first tokens over the strongest
competitors; detached no-op gets no gradient; no penalty within the
allowed isolation region; padding target IDs are rejected. This verifies
only the objective's local training behavior on synthetic logits. No
new training, validation, checkpoint, model superiority, or test result.
