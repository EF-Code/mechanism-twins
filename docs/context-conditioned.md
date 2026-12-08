# Context-conditioned counterfactual edits

The [output-risk experiment](intervention-aware.md) used a direction that depended on the edited operand and its requested shift, but not on the other operand. This test changes that one input and keeps trainable edit capacity and edit strength fixed.

## Protocol

Train twelve one-block, two-head transformers on full addition grids at moduli 23 and 31 (root seeds 5501 and 6211). All twelve achieve exact full-grid accuracy. Freeze the transformers. For each intervention site, independently partition identities by role into fit, tuning, and held sets. The primary evaluation holds out both endpoints of the edited operand's transition and the unchanged operand's identity in its context role. The secondary evaluation keeps the edited endpoints held out but uses context identities from the fit split. These splits concern the intervention learners, not original transformer training.

Each trained editor has 256 coefficients in a four-feature map, the same activation least-squares initialization, the same 140 optimizer steps and labeled fit examples, and the same output-risk objective. The **shared** arm uses Fourier differences alone. **True context** rescales the four features using bounded gains from four principal components of the other operand's observed key/value activations. The context transform is fitted only on fit-context identities and uses no output labels. **Shuffled context** uses the same activations and transformation, deranged separately within each edited transition and split so that the marginal context distribution is preserved but no probe gets its actual context feature. This does not change the receiver's actual other operand. A fourth diagnostic, **scrambled at test**, takes the true-context model and swaps only its context features at evaluation, without refitting it.

The primary comparison normalizes key and value blocks separately to half the fit-derived reference norms. The dose-tuned comparison gives all arms the same tuning set and includes abstention. No edited-slot donor activation or held answer enters a predictive editor. Full donor replay is the positive control and reads the actual donor state. In this architecture an operand's original key/value vectors depend on that token and its position; context conditioning is a candidate compensation for a compact edit, not a claim that natural replacement requires context.

## Results

Primary evaluation: 1,428 probes. Secondary evaluation: 2,654 probes. The training and tuning sets contain 11,416 and 1,684 intervention probes respectively across all models and sites.

| Edit, primary evaluation | Exact shifts | Mean circular error |
|---|---:|---:|
| No edit | 0/1,428 | 2.854 |
| Full donor replay | 1,428/1,428 | 0.000 |
| Activation least squares, fixed | 71/1,428 | 6.230 |
| Shared, fixed | 95/1,428 | 6.370 |
| True context, fixed | 96/1,428 | 6.011 |
| Shuffled context, fixed | 81/1,428 | 6.230 |
| True-context model, scrambled at test | 96/1,428 | 6.125 |
| True context, dose tuned | 0/1,428 | 2.854 |

At fixed strength, true context lowered pooled error relative to shared and shuffled edits in both seed groups. It beat shared on error in nine of twelve models and shuffled in seven. The exact-hit advantage over shared was one probe overall and reversed across seed groups (53 versus 58 and 43 versus 37). Scrambling the same editor at test reproduced the exact-hit count and worsened circular error in six models while improving it in six. On familiar-context probes, true and shuffled context tied on exact hits (149 each) and shuffled had slightly lower circular error (6.311 versus 6.335).

True context still more than doubled mean error versus no edit on the primary split. It improved 247 probes and harmed 875, and no model beat no edit on mean error at fixed strength. Dose tuning abstained at 23 of 24 true-context sites; the only nonzero dose covered 64 primary probes and did not change their predicted classes.

**Conclusion:** There is a modest relative error reduction for this context encoding at equal magnitude, but it does not yield reliable control or improve on no edit. The shuffled control and test-only scramble are not interchangeable: one asks whether aligned context helps during fitting, the other whether a fitted editor needs that context at test. Neither supports a general claim that the other operand enables exact counterfactual edits.

## Reproduction

Run the [Colab CPU notebook](../notebooks/context_conditioned.ipynb), or execute the two cohorts with NumPy and PyTorch:

```sh
python context_conditioned.py --seed 5501 --output context-5501.json
python context_conditioned.py --seed 6211 --output context-6211.json
```

[Summary data](../results/context_conditioned_summary.json) · [Full Colab run records](../results/context_conditioned_colab.json.gz)
