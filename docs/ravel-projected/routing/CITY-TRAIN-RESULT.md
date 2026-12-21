# Direct city-name loss: no gain on the joint endpoint

The [locked ablation](CITY-TRAIN-PROTOCOL.md) ran on frozen TinyLlama FP32. Each arm had eight updates and every one of the 16 training city prompts passed the unedited first-token gate. Training used 46 distinct official train-file pairs, disjoint in both city roles from the 42 diagnostic cases and the 28-row reserve. Training entities may repeat within training. This was a **known diagnostic**, not a blind benchmark. Runtime: 330 seconds.

| Arm | Country / 12 | Unrelated correct / 30 | Original name / 12 | Country and name / 12 |
| --- | ---: | ---: | ---: | ---: |
| No edit | 0 | 29 | 12 | 0 |
| Full swap | 11 | 3 | 4 | 4 |
| MDAS-style rank 8, native dose | 0 | 21 | 12 | 0 |
| Complement, no city loss | 10 | 3 | 5 | 3 |
| Complement, plus city loss | 10 | 5 | 5 | 3 |

**Decision:** Adding city-name loss did not improve the joint endpoint. It gained one joint success and lost one at the same intervention norm, leaving both methods at 3/12. It preserved two more unrelated answers, but still broke 24 of 29 previously correct ones. The earlier cross-fitted protected edit achieved 4/12 jointly on these cases; the direct objective did not improve on that diagnostic ceiling. The rank-eight direct interchange preserves the name more often but cannot switch the country at this budget. This is not a verdict on tuned MDAS.

The audit verified exact factual suffix parity with the prior no-edit and full-swap controls, reproduced name and joint classifications from text, checked matching complement norms, and verified that the scored pairs did not overlap reserve or training pairs. The separate allocation check confirmed entity-disjoint train vs. diagnostic or reserve; audit fixtures rejected mutations to the dose, reported city result and reference token IDs. Raw receipt SHA-256: `b3572348597aa23cfc928f6471eeea6dc42996af160453fd869aec4250005080`. See [raw receipt](city-train-receipt.json) and [audit](city-train-audit.json).

Do not open the reserve or publish on this evidence. The full-complement edit preserves almost the entire donor perturbation norm. A better next contrast is a tuned MDAS reference plus a selective edit evaluated across a predeclared range of strengths under both ordinary and qualified name-retention checks, rather than another change of loss at nearly full-swap strength.
