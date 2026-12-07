# Protocol: controlled XOR

## Hypotheses and access

For binary inputs `a`, `b`, and `s`, the target is `a XOR b`. The rule signal is computed by two ReLU units, yielding `ReLU(a-b) + ReLU(b-a)`. The shortcut signal is `s`. Both are mapped from 0/1 to −1/+1. The logit is a learned positive scalar times the weighted sum of the two signals. The routing weights are fixed at (1, 0), (0, 1), and (0.75, 0.25). Fit only the common scalar by deterministic full-batch gradient descent on the four concordant inputs.

1. **Observational access:** query any of the four inputs for which `s = a XOR b`. The two pure models have the same logit at every such input. A method using only those queries cannot distinguish them, even if it chooses inputs adaptively; with an equal prior and no identifying side information, its expected identification accuracy is 50%.
2. **Counterfactual input access:** query the other four inputs. These distinguish the pure models, so unconstrained black-box indistinguishability is **not** claimed. At the decision threshold, this input test does not distinguish the rule-only model from the mixed control.
3. **Internal intervention access:** for all eight ordered concordant recipient/donor pairs with opposite labels, replace just one scalar channel in the recipient with the corresponding donor activation. Report class flips and mean absolute logit change. The neutral control is all eight ordered same-label pairs, including self-pairs. This is a check for unintended change, not a control for distribution shift.

Only the source activations are observational; the patched joint hidden states from opposite-label donors are off the concordant support. The test therefore establishes sensitivity to the specified intervention in these known models. It does not establish natural causal pathways in a model whose representation is unknown.

## Extension to a blinded evaluation

- Train independent models on several task families where a latent rule and a planted proxy agree. Include pure, mixed, and unlabeled cases; keep models with uncertain ground truth out of the primary identification score.
- Keep task families and training seeds disjoint between development and evaluation. Randomize identifiers, hide routing metadata, and vary channel permutations and invertible rotations. Report oracle-coordinate and coordinate-free access as different conditions.
- Compare restricted output-only identification, activation probes, and intervention predictors under named access and query budgets. Also report a black-box counterfactual input baseline when such inputs are allowed.
- Freeze candidate interventions before scoring. Use error in predicting held-out signed logit changes as the primary metric and class flips as a secondary metric. Report failure cases where multiple hypotheses remain compatible with the allowed evidence.

## Related work

- Zhong et al., [The Clock and the Pizza](https://arxiv.org/abs/2306.17844): different learned algorithms can solve the same modular arithmetic task.
- Geiger et al., [Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability](https://www.jmlr.org/papers/v26/23-0058.html): a formal account of how model interventions can test explanatory abstractions.
- Méloux et al., [Everything, Everywhere, All at Once: Is Mechanistic Interpretability Identifiable?](https://proceedings.iclr.cc/paper_files/paper/2025/hash/51157713f1f1f572a05647e1aef1b1ed-Abstract-Conference.html): multiple explanations can satisfy commonly used interpretability criteria. The proposed evaluation concerns predictive discrimination under explicit access constraints, not a claim of unique internal explanation.
