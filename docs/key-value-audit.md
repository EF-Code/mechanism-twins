# Key/value audit: the two paths must be coordinated

The [one-operand phase test](phase-shift.md) found that replacing a whole token reliably shifted the answer, but replacing only its attention value often did not. This experiment separates changing what an operand contributes from changing how attention weights it.

## Design

Two Colab CPU runs retrained 12 one-block, two-head transformers on complete addition tables for moduli 23 and 31. Eleven fit their full tables; one reached 99.43%. We retained all targets. The audit uses 10,182 probe events, following the same held-identity and signed-offset rule as the phase test. The models are fresh fits, and the sampled right-operand split is not identical to that in the phase run; compare conditions within the audit.

For each probe, we change one operand. A **key-only** edit copies that operand's donor key and recomputes attention over all positions, leaving values unchanged. A **value-only** edit changes just its value and keeps attention weights fixed. A **joint** edit copies both. The readout query, the other operand, and downstream weights are unchanged across interventions. Both the original and joint attention replays were checked against ordinary model execution. Joint versus whole-token logits differed by at most 0.00031, and gave the same success counts.

With attention weights `A` and value matrix `V`, the context change decomposes exactly:

```
change in context = (delta A) V + A (delta V) + (delta A)(delta V)
```

We decode the first two terms added to the original context to test what happens if the mixed term is omitted. We also decode the mixed term alone and relay the joint change through one head at a time. These interventions operate before the downstream nonlinear feed-forward block; they do not assume output accuracy decomposes additively.

## Results

| Intervention | Exact requested shift | Rate |
|---|---:|---:|
| Whole input-token replacement | 10,181 / 10,182 | 99.99% |
| Joint key and value replacement | 10,181 / 10,182 | 99.99% |
| Key only | 341 / 10,182 | 3.35% |
| Value only | 5,933 / 10,182 | 58.27% |
| Additive effects, omitting the mixed term | 5,260 / 10,182 | 51.66% |
| Mixed term only | 276 / 10,182 | 2.71% |
| Joint replacement in head 0 only | 2,969 / 10,182 | 29.16% |
| Joint replacement in head 1 only | 3,541 / 10,182 | 34.78% |

Neither isolated edit produced the correct shift on **3,994** probes where the joint edit did. The value-only edit was stronger than the additive approximation in 11 of 12 targets, and which single head was stronger varied across models. Counts are pooled probe events, not independent replications.

## Interpretation

The keys' low standalone success does not imply that routing is unimportant: changing the keys can matter greatly when the values change at the same time. The mixed term was weak in isolation, but omitting it from the full change removed nearly half the exact successes. The joint replay is a positive control implied by this one-block architecture, not discovery of the learned addition algorithm. The result motivates a low-rank test that preserves key/value coordination, evaluated against matched non-Fourier edits. It does not show that any particular harmonic or head uniquely implements addition.

## Reproduce

[Open the Colab notebook](https://colab.research.google.com/github/EF-Code/mechanism-twins/blob/main/notebooks/key_value_audit.ipynb). It embeds and checks the source. See the [summary counts](../results/key_value_summary.json) and [per-target, per-shift archive](../results/key_value_colab.json.gz).
