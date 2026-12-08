# Training edit directions for output error

The [calibration experiment](error-calibration.md) found that withholding harmful edits lowered pooled circular error, but the tested edits rarely produced the exact counterfactual. This follow-up asks whether learning the edit direction against output error, instead of only matching activations, improves held-out performance.

## Design

Fit twelve one-block, two-head transformers on full modular-addition grids at moduli 23 and 31. The root seeds are 4273 and 4927. Freeze the transformer before editing. Ten models reach exact grid accuracy; include all twelve. Partition operand identities into disjoint fit, tuning, and held sets for each operand position. Both endpoints of a tested transition are held out of fitting and tuning. This measures edit generalization, not unseen arithmetic inputs to the original transformer.

All methods share the same four features from two Fourier frequencies chosen by tuning-set activation reconstruction. A linear map produces one key and one value direction. Its rank is at most four before independent block normalization. Fit-set displacements alone determine the reference magnitude for each signed offset and block. Normalize each block to that magnitude times a dose; use a common half-dose as the main fixed comparison. In a separate comparison, give each method the same tuning data and six-dose menu, including no edit, and choose the dose that minimizes tuning circular error. This is a per-model, per-position policy, not an example-level gate.

- **Activation least squares:** fit the normalized activation table on fit identities.
- **Activation angular:** start from least squares and optimize cosine agreement on the same fit transitions the output objectives see. Include a squared penalty on movement from the initialization.
- **Output risk:** use the same initialization, transitions, parameterization, and optimization steps. Through the frozen transformer, minimize the softmax expectation of normalized circular error plus 0.15 times cross-entropy and the same initialization penalty. This arm uses correct shifted output labels and model responses on fit examples, unlike the activation-only objectives.
- **Mixed:** add 0.25 times the angular loss to the output-risk objective. It uses both fit-set evidence streams.

No held answers or donor states construct predictive edits. Full donor replay reads held donor states only as a positive control. The primary offsets are ±1, ±3 and ±5 (6,980 held probes); the additional offsets ±2 and ±4 (4,198 probes) share the same model fits and partitions and were not used to fit or tune edit strength. Report checkpoint-level paired results; probes sharing models or operand identities are not independent.

## Results

Primary offsets. Coverage is the proportion of probes assigned a nonzero dose.

| Edit | Exact shift | Mean circular error | Coverage |
|---|---:|---:|---:|
| No edit | 0.00% | 2.881 | 0.0% |
| Full donor replay | 99.89% | 0.008 | 100% |
| Activation least squares, half-dose | 4.67% | 5.369 | 100% |
| Activation angular, half-dose | 4.40% | 5.312 | 100% |
| Output risk, half-dose | 6.28% | 5.486 | 100% |
| Mixed, half-dose | 6.05% | 5.482 | 100% |
| Activation least squares, tuned | 0.16% | 2.895 | 12.5% |
| Activation angular, tuned | 0.16% | 2.874 | 4.0% |
| Output risk, tuned | 0.69% | 2.860 | 6.6% |
| Mixed, tuned | 0.63% | 2.862 | 11.0% |

At equal half-dose, output-risk training increased exact shifts over least squares in nine of twelve models, but made mean circular error worse in ten. It made 1,383 probes closer and 3,640 farther from the intended sum than no edit. The optimization objective fell on fit transitions (mean of the first ten versus last ten batches: 4.241 to 3.105), which does not establish held-out benefit.

Tuning selected no edit at 21 of 24 output-risk sites. The tuned output-risk policy was better than no edit in one checkpoint and tied in eleven, with all 48 primary exact hits coming from that one model. Pooled circular error shifted from 2.927 to 2.927 in the first cohort and from 2.826 to 2.779 in the second. On additional offsets, tuned output risk reduced pooled error from 3.210 to 3.154, again with one checkpoint improving and eleven tying. Manual full replay matched direct donor logits within 0.000140.

## Decision

This objective changed the exact-hit/error trade-off, not the reliability of a shared four-feature direction. The tuned arm does not establish a replicated error reduction. The previous selective-edit result also does not transfer automatically to this new cohort and protocol. A separate study could test whether conditioning directions on the recipient context, or allowing a richer representation, breaks the bottleneck. That is a hypothesis, not an identified cause: these experiments do not separate feature capacity, fit supervision, and objective mismatch.

## Reproduction

Run the [Colab CPU notebook](../notebooks/intervention_aware.ipynb), or use:

```sh
python intervention_aware.py --seed 4273 --output aware-4273.json
python intervention_aware.py --seed 4927 --output aware-4927.json
```

[Summary data](../results/intervention_aware_summary.json) · [Colab run records](../results/intervention_aware_colab.json.gz)
