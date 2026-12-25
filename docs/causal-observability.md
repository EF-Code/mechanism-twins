# Causal observability: an identifiability counterexample and negative comparison

The [transformer audit](transformer-observability.md) established exact complete-cut erasure as a sufficient condition for identical runtime output. Does that establish the absence of a causal effect in a higher-precision reference? The answer is **no**, even with all consumed cut states available. We tested this on known-route, frozen, learned scalar regressors, and compared the proposed gate with a conventional calibrated measurement.

See the [protocol](causal-observability-protocol.md), including arXiv, alphaXiv and Anthropic sources. The model is a deliberately tractable positive/negative control, not a language model or an attempt to improve model capability.

## Design and verification

Four independent fits learn a scalar mapping from three ReLU hinge features and an intercept. All learned hinge weights are positive. Three graph variants process A alone, B alone, or their mean. Each cohort's variants share the same learned mapping, and identical A/B values produce bitwise identical output across all three twins. The readout is learned; route topology is imposed, so this experiment cannot demonstrate discovery of an unknown learned route.

We verify actual ONNX graph reachability and inspect complete consumed cut tensors at stored input pair, joined scalar and hidden vector. All arithmetic operators are F32; the F16 configurations insert explicit cast-and-restore storage boundaries. ORT CPU is single-threaded with graph optimizations disabled. Calibration and held sets are disjoint, 512 each per model fit. Both sensor coordinates are perturbed in separate trials at four fixed nonzero doses plus sham, with prespecified random signs. The same cases recur across configurations, so counts are descriptive, not independent-sample confidence intervals.

The oracle evaluates the frozen fitted function by scalar F64 arithmetic and independently by integrating its piecewise constant derivative over the interval between base and changed latent input. Maximum disagreement was 2.220e-16, with every effect label agreeing. Uncast ORT versus reference baseline maximum discrepancy was 9.060e-8. All **340,248** full-cut erasures (calibration and held, including sham) satisfied downstream equality. The entire audit repeated exactly, and a third independent invocation reproduced the compressed archive byte-for-byte.

## Held finite-effect detection

196,608 non-sham comparisons, of which 102,800 show a reference effect above absolute 1e-8. Of these, **26,944 (26.21%)** have exact runtime state erasure. With both input and hidden F16 storage at the smallest dose, 6,188 of 6,376 reference-active pairs erase (97.05%). At the two largest doses there were no reference-active erasures in that configuration.

| Method | Correct effect | False effect | Correct absence | False absence | Abstained |
|---|---:|---:|---:|---:|---:|
| Naive nonzero runtime response | 75,856 | 0 | 93,808 | 26,944 | 0 |
| Matched paired rank, all examples | 70,082 | 0 | 65,536 | 0 | 60,990 |
| Matched survivor-only rank + erasure abstention | 69,570 | 0 | 0 | 0 | 127,038 |
| Topology certificate + matched all-example rank | 70,082 | 0 | 65,536 | 0 | 60,990 |
| Topology certificate + matched survivor rank | 69,570 | 0 | 65,536 | 0 | 61,502 |
| Topology certificate alone | 0 | 0 | 65,536 | 0 | 131,072 |

“Absence” here means the finite reference effect is within 1e-8, not that the model lacks a dependency under every possible input. The 65,536 topology-certified absences correspond to genuinely disconnected routes. A further 28,272 reference-zero pairs have structural paths but lie on flat portions of the function. The tested intervals cannot certify them absent. Their stored equality alone cannot distinguish flat regions from erased active effects.

The conventional paired method already avoids every observed false effect and false absence. Adding the topology oracle to it changes no decision. The proposed survivor-conditioned gate loses **512 correct effect decisions**, with no gain in wrong-call count over the stronger matched baseline. Even with identical topology access, the candidate loses to the all-pair control on this experiment. All-pair empirical interval misses were 4,048/196,608 (2.06%); survivor-conditioned misses 2,226/75,856 survivors (2.93%). These are descriptive coverage quantities on different populations, not conditional error guarantees.

## Exact state-only identifiability barrier

Consider a fixed fitted function with its first hinge at 1/4 and all positive hinge weights. For the same positive intervention on a connected route (dose 2^-19), choose base values x_minus = 1/4 - 2^-18 and x_plus = 1/4 + 2^-18. Both sensors begin at their corresponding base values. One pair remains below the hinge, so its finite reference effect is zero. The other lies above the hinge, giving a positive finite reference effect. This also holds for the mean-route graph, where the effective dose is half.

In half storage, all four pre/post sensor values round to 1/4. Consequently, the *entire recorded pair*, not merely a partial activation, is identical in the two cases. The same model, dose, varied route, precision configuration, runtime, consumed input pair, joined scalar, hidden vector and logits are all shared. The pre-storage real values are not part of this observation.

Let O be that complete observation and L one of two oracle labels (reference effect or no reference effect). Two examples with exactly the same O and different L force any deterministic binary rule g(O) to give the same label to both; it must be wrong on at least one member. If two examples are equally likely, even randomized binary rules have expected error at least 1/2 on the pair. An abstaining rule can avoid the false claim, but it cannot recover the label from O. A rule given the original unrounded input or a reference evaluation has a different information set.

All **24** designed witness pairs (four independently fitted readouts, three known routes, two latent-storage variants with F16 input) satisfy this criterion in actual runtime and the independent double-precision oracle. For the first A-only fit the two reference contrasts are 0 and approximately 7.63e-7. These are constructed witnesses, not 24 independent random discoveries or a claim about collision prevalence in arbitrary trained systems.

This is a precise limitation of an observation map. It follows from non-injectivity and known causal structure, not a new mathematical theorem. It does not imply that mechanistic interpretability with complete access to the original model and unrounded inputs is impossible.

## Research decision

The strong conventional baseline wins the comparison. Do not multiply similar precision sweeps or claim a frontier improvement. A genuinely stronger next step is external validation of observability claims under differing **semantic** routes and a nontrivial independently specified causal ground truth. The obstacle revealed here is fundamental to this restricted observation interface; improved inference from it cannot eliminate ambiguity without additional information.

## Reproduce

Python 3.12.16 with numpy 2.3.5, onnx 1.19.1 and onnxruntime 1.23.2. No external model, data or GPU required.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python causal_observability.py --verify-repeat > causal_observability.json
gzip -n -9 -c causal_observability.json > causal_observability.json.gz
cmp causal_observability.json.gz results/causal_observability.json.gz
```

[Full machine-readable results](../results/causal_observability.json.gz): 480 cohort/configuration/route/condition rows, seed and coefficient records, oracle parity, calibrated decision counts and collision witnesses. Existing 11 unit tests pass. Exact archive equality is tied to the recorded software and arithmetic environment.
