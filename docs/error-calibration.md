# Calibration and selective interventions

The [fixed-scale audit](fixed-scale.md) found a gap between exact hits and average circular error. This experiment tests whether choosing a smaller edit or leaving the model alone can reduce error on held operand identities.

## Design

Train twelve new one-block transformers on full modular-addition grids at moduli 23 and 31 (root seeds 2713 and 3181). Ten reach 100% grid accuracy; retain all twelve. Split operand identities by position into fit, calibration, and held groups. Select the split using identity geometry only, ensuring enough transitions in each scored group. Both endpoints of each calibration or test transition belong to its designated group. Holdout is for the intervention policy, not arithmetic training.

Use the previous Fourier and rank-four periodic-kernel directions. The same calibration identities choose each predictor's activation-reconstruction settings and supply labeled intervention outcomes for the two policies. Calibration labels are therefore additional evidence, not zero-shot. All held labels are reserved for scoring except in the explicitly privileged retrospective oracle.

- **Fixed strength:** choose one action per model, operand position, and direction family by minimum mean calibration circular error. The action menu includes withholding the edit, five preassigned fit-derived sizes (6.25%, 12.5%, 25%, 50%, 100%), and the unscaled proposal.
- **Per-example gate:** for each nonzero action, predict its decrease in circular error relative to no edit from a ridge model fit on calibration outcomes. Inputs are clean and edited logit margins, centered logit change magnitude, absolute attention change, and shift magnitude. They exclude output-class identities, donor activations, and the requested answer. Choose the predicted best action if predicted gain exceeds 0.25; otherwise abstain. This policy evaluates candidate interventions to obtain features; it is not a pre-forward predictor or a compute saving.
- **Retrospective menu oracle:** choose the action with smallest actual held error. This uses answers the policies cannot access. It measures remaining headroom for this discrete menu only.

Use primary offsets ±1, ±3 and ±5 for calibrating and testing, and report ±2 and ±4 as a secondary offset set with no additional calibration. The two groups reuse the same models and identity partitions.

## Results

Primary: 7,352 held probes; secondary: 4,230. Calibration: 7,628 probes covering both operand positions in the twelve models. Exact-hit rates include cases in which the policy withheld the edit. Coverage counts choices of actions other than no edit, even if a proposal has zero norm.

| Intervention | Primary mean circular error | Exact shifts | Primary edit coverage |
|---|---:|---:|---:|
| No edit | 2.874 | 0.00% | 0.0% |
| Fourier, unscaled | 4.219 | 4.09% | 100% |
| Fourier, calibrated fixed strength | 2.756 | 2.05% | 27.4% |
| Fourier, per-example gate | 2.727 | 1.92% | 17.6% |
| Kernel, unscaled | 2.933 | 1.63% | 100% |
| Kernel, calibrated fixed strength | 2.784 | 1.21% | 17.7% |
| Kernel, per-example gate | 2.787 | 1.16% | 13.3% |
| Retrospective Fourier oracle | 2.059 | 7.33% | Not a predictive policy |

The Fourier gate reduced pooled mean error by 5.1% relative to no edit and 35.4% relative to the unscaled Fourier policy, at the cost of fewer exact shifts than unscaled editing. It improved 489 primary predictions, worsened 134, and left the circular error unchanged on the rest. The gain relative to no edit was present in both seed cohorts, but concentrated: it reduced error in four models, tied in seven, and worsened one. The calibration-chosen fixed policy chose no edit at 17 of 24 Fourier sites and 20 of 24 kernel sites. The kernel gate did not beat calibrated fixed strength. For secondary shifts, the Fourier gate reduced error from 3.140 to 3.078, with three model-level wins and nine ties.

This is evidence that selective edits can reduce pooled error in this setup, not that either direction reliably realizes the intended shift. A simple calibrated strength captures much of the benefit. The retrospective Fourier oracle leaves room for better selection, but even with test labels available to choose the best listed action it reaches only 7.33% exact. Reducing harm and expanding the set of realizable shifts are separate problems.

## Reproduction

Run the [Colab CPU notebook](../notebooks/error_calibration.ipynb), or use the CLI from a checkout with NumPy and PyTorch:

```sh
python error_calibration.py --seed 2713 --output calibration-2713.json
python error_calibration.py --seed 3181 --output calibration-3181.json
```

[Summary data](../results/error_calibration_summary.json) · [Colab run records](../results/error_calibration_colab.json.gz)
