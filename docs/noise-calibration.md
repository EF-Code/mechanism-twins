# Independent noise calibration at 32 identifying patches

The [near-miss study](near-absence.md) showed that a 35% increase in actual measurement SD made rejection unreliable. We retained its acquisition rule and budget of 32 identifying patches. Each simulated target also has 17 extra independent readings of one sham, an intervention with an unknown fixed mean that provides no evidence to distinguish candidates. Their centered sample variance has 16 degrees of freedom and is independent of the identifying measurements.

Conditional on the candidate-only patch design, a listed candidate's squared in-plane residual q divided by the true variance is chi-square with two degrees of freedom. If s² is the independent sham variance, then 16 s² divided by the true variance is independently chi-square with 16 degrees of freedom. The exact upper-tail probability for q/s² is (1 + q/(16 s²))^(-8). Reject the library only if every listed candidate is rejected at 0.05 (equivalently, apply this decreasing tail function to the minimum in-plane residual). If one candidate is true, this cannot reject more often than testing that candidate alone. This is a single fixed-budget rule.

All comparisons use this same in-plane statistic: fixed nominal SD of 0.12 logits, plug-in sham SD with a known-variance tail, finite-sample sham Studentization, and oracle true simulation SD. The oracle is not available to the calibrated rule. Each of two new roots generates 600 targets per family. The close omitted candidate is 0.09 radians from its nearest listed neighbor. Noise and geometry are paired across conditions and methods. A stale-sham control applies the 35% SD increase only to the identifying measurements.

## Held-out gated-interaction family

Percentages are given as root 103123 / 117617.

| Regime and target | Fixed nominal | Sham plug-in | Sham studentized | Oracle scale |
|---|---:|---:|---:|---:|
| Nominal, listed | 4.2 / 4.0 | 6.5 / 5.7 | 4.3 / 3.5 | 4.2 / 4.0 |
| Nominal, near omission | 30.2 / 30.3 | 33.3 / 34.7 | 24.5 / 27.0 | 30.2 / 30.3 |
| Shifted, matched sham, listed | 16.5 / 14.7 | 6.5 / 5.5 | 4.5 / 3.8 | 4.2 / 4.0 |
| Shifted, matched sham, near omission | 39.2 / 43.0 | 20.8 / 20.2 | 15.8 / 14.3 | 18.2 / 17.8 |
| Shifted, stale sham, listed | 16.5 / 14.7 | 19.2 / 17.3 | 14.7 / 13.3 | 4.2 / 4.0 |
| Shifted, stale sham, near omission | 39.2 / 43.0 | 42.8 / 45.3 | 35.2 / 37.8 | 18.2 / 17.8 |

With matched shams under the noise shift, Studentization reduced false rejection by 12.0 and 10.8 percentage points versus the fixed rule (paired 95% bootstrap intervals for the reductions: 9.5–14.7 and 8.5–13.5 points). It detected only 14–16% of close omissions, compared with about 18% given the true noise scale. The fixed rule's higher detection rate came with much higher false rejection. The reports contain per-family rates and paired intervals. No rank-degenerate designs occurred.

The guarantee requires independent Gaussian errors with a common variance in sham and identifying measurements. The stale-sham control shows that contemporaneous but unrepresentative shams could fail as well. This does not address correlation, hypothesis prediction error, or mismatch outside the candidate plane. For measured interventions, compare repeatability on sham and identifying patches before increasing the acquisition budget.

The [frozen BERT-Tiny audit](frozen-noise-audit.md) compares repeatability and actual activation-storage errors in shams and live patches at the same budget.

## Reproduce

```sh
python -m unittest -v
OPENBLAS_NUM_THREADS=1 python noise_calibration.py --root 103123 --output results/noise_calibration_103123.json
OPENBLAS_NUM_THREADS=1 python noise_calibration.py --root 117617 --output results/noise_calibration_117617.json
```

The two runs used NumPy on CPU, with no training. Full reports: [103123](../results/noise_calibration_103123.json), [117617](../results/noise_calibration_117617.json).
