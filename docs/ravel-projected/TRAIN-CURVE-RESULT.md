# Four-update training-only RAVEL curve

All three arms exited 0 on CPU. The official training data supplied eight
unique Country pairs, four Language and four Continent pairs, before arm
specific repetition. The fixed two-example Country probe was from the first
training minibatch and intentionally measures **fit**, not validation or
transfer. The run did not load the context/entity validation/test files.

| Reduced arm | Country CE at 0 | 1 update | 4 updates | Median update seconds | Arm elapsed seconds, probes included |
|---|---:|---:|---:|---:|---:|
| DAS | 8.12641 | 8.06406 | 7.94963 | 10.674 | 60.626 |
| MDAS | 8.12641 | 8.03503 | 7.87911 | 11.164 | 64.558 |
| Projected MDAS | 8.12641 | 8.06376 | 7.94965 | 13.460 | 72.869 |

Projected MDAS detected gradient conflict in all four steps, applying
coefficients −0.009751, −0.005990, −0.005586, and −0.007843. It reduced the
seen-training CE, but less than the matched summed-objective MDAS arm.
No unseen test or validation was promoted or run, and there is no evidence
of a cause/isolation gain. The measured projected update cost was about
20.6% higher than MDAS on this run (medians, one machine, four updates).
Born-frozen donor activations can be cached to test a separate wall-time
hypothesis only after measured logit/gradient/generation parity on these
official TinyLlama inputs; that is not a change to model performance.

Exact receipts: [DAS](receipts/train-curve-das.json),
[MDAS](receipts/train-curve-mdas.json),
[projected MDAS](receipts/train-curve-projected.json).
