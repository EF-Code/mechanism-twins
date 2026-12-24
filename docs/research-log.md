# Research log

Mechanism Twins is a standalone project within [Applied Machine Hermeneutics](https://github.com/EF-Code/applied-machine-hermeneutics). The experiments separate three questions: whether a model computes the right answer, whether a proposed interpretation predicts what an intervention will do, and whether the evidence distinguishes it from credible alternatives.

| Stage | Question | Result and limit |
|---|---|---|
| [v0.1: Controlled XOR](protocol.md) | Can identical scores conceal known differences? | Yes. Controlled rule and shortcut routes responded to different patches. The routes were built in; this did not recover a learned mechanism. |
| [v0.2: Blinded targets](blinded-interventions.md) | Can calibration or a shared neural correction improve intervention forecasts? | Thirty-two target-specific patches improved ridge markedly. A neural correction did not consistently beat calibrated ridge. |
| [v0.3: Calibration sweep](calibration-sweep.md) | Does the learned predictor transfer under separate task and depth shifts? | It improved pooled error at every tested budget in both runs. Unseen depth was harder, and pooled wins did not hold in every condition. |
| [v0.4: Transformer transfer](transformer-transfer.md) | Does the result survive on trained modular-addition attention models? | The neural predictor reduced mean absolute error by 5.5% with no target patches and 17.0% with 64, but lost on zero-calibration direction accuracy. The exact Fourier control did not identify the learned models' circuits. |
| [v0.5: Fourier audit](fourier-audit.md) | Does the proposed subspace stand out under ablation? | Matched principal components reproduced most of the damage. The low-energy comparison reversed across intervention sites. |
| [v0.6: Operand phase](phase-shift.md) | Does a one-operand edit produce the exact signed sum shift? | Reversing the edit reversed its directional preference, but exact shifts were rare. Matched PCA won 10.81% to 7.67%. Whole-token replacement succeeded in 100% of probes and replacing values with frozen attention succeeded in 56.03%. |
| [v0.7: Key/value audit](key-value-audit.md) | Why does a value-only edit fall short? | Exact shifts: 3.35% with keys only, 58.27% with values only, 99.99% jointly, and 51.66% when the mixed term was omitted. The joint replay is a positive control, not an algorithm identification. |
| [v0.8: Joint Fourier edit](joint-fourier.md) | Can a compact Fourier edit recover the effect of coordinated key/value substitution? | At matched edit norms, Fourier beat interpolation (6.73% to 2.65% exact) but not donor-informed PCA (15.28% to 16.58%). Full substitution achieved 100%. |
| [v0.9: Periodic-kernel comparison](periodic-kernel.md) | Does Fourier beat a tuned competitor with the same evidence and search budget? | At matched size, exact rates were 7.89% and 7.78%; the ordering reversed on additional offsets. Native Fourier produced more exact shifts but worse circular error. |
| [v0.10: Fixed-scale audit](fixed-scale.md) | Do predictive edit directions differ at a fit-derived magnitude independent of either method? | Fourier increased exact primary hits (4.16% vs. 2.31% at half dose), but did not improve circular error. Actual donor directions reached 76.09% at full fixed dose versus 4.70% for Fourier. |

| [v0.11: Selective edits](error-calibration.md) | Can calibration reduce harmful edits? | The Fourier gate lowered pooled mean error by 5.1% versus no edit and edited 17.6% of probes, but improvements were concentrated and exact shifts remained rare. |

| [v0.12: Output-risk training](intervention-aware.md) | Does direct output supervision improve compact edit directions? | At fixed dose, output-risk training increased exact hits from 4.67% to 6.28% but raised circular error. With dose tuning, all 48 primary exact hits came from one checkpoint. |

| [v0.13: Context-conditioned edits](context-conditioned.md) | Does the actual other operand help an equal-size, equal-parameter edit? | It lowered pooled error versus shared and shuffled edits on the double holdout, but exact hits barely changed versus shared and error more than doubled versus no edit. |

| [v0.14: Rank and evidence](rank-evidence.md) | Is the main obstacle a small output space or predicting directions in that space? | Rank-16 donor projections reached 61.02% exact; fit-only predictions reached 3.71% in the same space and barely changed without the rank restriction. |

| [v0.15: Activation evidence budget](activation-budget.md) | Does more activation supervision rescue the fixed predictor? | With 6 to 16 identities, native exact hits rose from 1.56% to 4.30% but mean error rose from 4.798 to 6.222. Fixing magnitude reduced the difference; neither budget beat no edit. |

| [v0.16: Input features](input-features.md) | Can different features lower error at the same evidence budget and loss? | Circular anchors reduced error versus Fourier and shuffled features in both cohorts, but remained well above no edit. |

| [v0.17: Objectives and combined variants](objectives-factorial.md) | Does changing the loss help alone or with more data and alternate features? | Output-aware losses increased exact hits but not mean accuracy. The full mixed combination reached 2.96% exact against 0.54% originally, with slightly higher error; no edit remained better on mean error. |

| [v0.18: Independent key/value doses](block-dose.md) | Does the shared dose constrain the fit-only editor? | Separate doses did not beat shared calibration or no edit. Actual donor directions cut error by 31.9% under the same scaling. |

| [v0.19: Storage-precision floor](storage-floor.md) | Can storage rounding alone generate apparent effects in a frozen control? | Yes. A held sham-calibrated threshold greatly reduced false calls, but recovered only 13.3% of positive contrasts under extreme float16 nuisance scaling. Synthetic numerical diagnostic only. |

| [v0.20: Frozen trained-checkpoint floor](frozen-mnist-floor.md) | Does the storage-floor diagnostic survive on a real trained classifier? | A frozen MNIST checkpoint preserves all argmax labels yet has sizeable cross-precision margin differences. Held sham calibration removes observed false calls while suppressing weak F16 contrasts. One checkpoint, CPU only. |

| [v0.21: Measurement calibration uncertainty](frozen-mnist-uncertainty.md) | Do calibrated null thresholds transfer across brightness conditions? | Four disjoint MLP cohorts showed variation in held null coverage and calibration transfer. |
| [v0.22: Independent CNN precision floor](frozen-cnn-floor.md) | Does the measurement floor survive a different trained architecture and preprocessing? | Yes. ORT and NumPy agree on 1,024/1,024 fresh predictions; unchanged F16 rank calibration calls 150/512 nulls at 1% darkening versus 27/512 with matched calibration. Exhaustive 8-bit input enumeration finds no stored change at 0.001%. |

## Synthesis

**What the experiments support.** Equal behavioral scores can conceal different causes in designed controls. Labeled interventions add information beyond ordinary examples; their value and the benefit of neural predictors depend on the target and evidence budget. In the learned modular-addition transformers, jointly replaying an operand's keys and values reproduces natural replacement. The corresponding isolated effects do not capture the joint effect.

**What the experiments do not support.** The Fourier representation shows directional information and sometimes wins on exact shifts. This advantage does not translate into consistently smaller circular error or reliable counterfactual control. Fit-derived scaling retains the gap to actual donor directions, and matched non-Fourier edits often perform similarly. None of these results establishes a unique learned circuit or shows that humans make better intervention decisions with the explanation.

**Decision.** Close the magnitude-matched direction comparison. A separate calibration test showed that abstention and dose selection reduce pooled error, but answer-aware selection within the same menu still has a low exact-hit ceiling. The output-risk follow-up did not show a replicated reduction in circular error, so this line is complete without another sweep of the same four-feature edit. A new line of work should pose a different causal question, with independent task or architecture holdouts and an explicit evidence budget, rather than tune the compact edit repeatedly on similar grids. The context test likewise did not beat no edit. To distinguish limits of the edit subspace from limits of inferring a held identity, compare donor-informed rank projections with fit-only predictions under controlled evidence budgets. That diagnostic found both a loss from rank restriction in the full replay control and a much larger gap between donor projections and fit-only predictions at rank 16. The tested learner remained poor without rank restriction. The compact-edit sweep is complete; a future study would need new predictive evidence or a different hypothesis.

## Controlled error-reduction sequence

The [data-budget study](activation-budget.md) varies fit identities only. The [feature study](input-features.md) then compared input representations on the same evidence and reconstruction objective. The [objective and factorial study](objectives-factorial.md) completed this sequence on disjoint cohorts. Combining the changes produced more exact shifts but did not beat no edit on average error. A claim of useful editing requires both measures, with abstention and edit size reported. In all three, distinguish hitting the requested shift from reducing average error.
