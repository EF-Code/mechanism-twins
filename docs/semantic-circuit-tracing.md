# Circuit-tracing fidelity: exact graph reconstruction is not semantic identification

The central idea adapted from [Anthropic's Circuit Tracing research](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) is to separate graph reconstruction, perturbation faithfulness and mechanistic interpretation. Their approach builds local replacement-model attribution graphs for language models. Here we instead exploit the known small ReLU architecture to obtain exact finite-difference graphs, then test their compositional interpretation and transport on benign semantic scene classifiers. This is **not** an implementation or replication of Anthropic's language-model tools. See [protocol and other primary sources](semantic-circuit-protocol.md), particularly [DeepLIFT](https://arxiv.org/abs/1704.02685) for the known rescale identity.

## Setup and validation

Three folds partition complete left-object groups, with 864 training, 216 calibration and 216 held scenes each. Held groups are disjoint across folds and individual categories occur in training. Twelve unconstrained learned classifiers (shape equality, color equality, their AND and OR, three seeds) plus three untrained controls are frozen before evaluation. Each calibration and held cohort has 150 complete four-corner semantic rectangles. Every rectangle changes only the right object's shape or color, preserving the left identity. The oracle truth table is specified independently. Nine trained models classify all held scenes correctly, the other three fail some held cases and remain included.

For one ReLU, the finite difference satisfies delta_h = s * delta_z, where s is its secant multiplier. Across the two hidden layers we multiply this identity along edges, with a deterministic derivative convention for zero change. Each cut's contributions must sum to observed logit change. This is a DeepLIFT-style propagation, not a new attribution algorithm. The graph is descriptive because it reads both endpoints.

All **23,490** graph and sham checks passed, including calibration, held and untrained controls. Maximum conservation error was 1.954e-14. An independently constructed ONNX Runtime CPU F64 network agreed with NumPy's full hidden states and logits to 1.421e-14 on all scenes; every label agreed. Exact held trace sums also matched independent-runtime differences to 1.421e-14.

## Observation 1: exact reconstruction does not give a unique compositional attribution

Define the semantic mixed difference for a rectangle by

```
I = f(1,1) - f(1,0) - f(0,1) + f(0,0).
```

It equals the difference between two shape changes at different color relations, and also the difference between two color changes at different shape relations. Both expressions are exact. Propagate each expression separately through the original frozen graph and compare its first-hidden neuron contributions. Their sums are equal, but their vectors need not be.

| Program | Held rectangles | Correct four-corner truth table | Distinct first-hidden interaction vectors | Distinct vectors on correct tables |
|---|---:|---:|---:|---:|
| Shape | 450 | 450 | 450 | 450 |
| Color | 450 | 450 | 450 | 450 |
| AND | 450 | 425 | 441 | 416 |
| OR | 450 | 410 | 442 | 402 |
| **Total** | **1,800** | **1,735** | **1,783** | **1,718** |

All 900 pure shape/color truth tables have **zero label interaction**, but nonzero mixed logit interaction under the 1e-9 tolerance. Thus a logit interaction alone cannot establish a semantic interaction. The first-hidden path disparity exists even in fully correct rectangles, and is not simply a sign of inaccurate classifiers. In contrast, last-hidden contributions agree between paths to 1.777e-15 because the final readout is linear and the component differences telescope.

One deterministic witness comes from the first shape model. In order 00, 10, 01, 11, its logits are -19.543330, 6.141176, -21.054242, 6.062351. Its labels are exactly the shape program, with label mixed difference zero; the logit mixed difference is 1.432088. Both hidden-path interaction contribution vectors sum to 1.432088, yet have L1 distance **3.567524**. Full vectors, source scene IDs and logits are stored in the report. This concretely separates conservation from unique semantic explanation; the ambiguity is for these chosen finite-difference attributions, not a general impossibility theorem for attribution.

## Observation 2: graph transport and simple baselines

7,200 held natural edge comparisons in trained models; 600 per model. The target first-hidden state difference is observed, but target final state/output change must not be used by forecasting methods. Base output is available to every method. The contextual mean graph is calibrated from separate left-object groups and compared with an ordinary local frozen-gate graph, pooled calibration and a scalar control. The extra opposite-context methods are *separate diagnostics*: they use an actual measured companion edge of the held rectangle, which the matched-calibration methods do not receive.

| Method | Logit-difference MAE (lower better) | Effect sign agreement | Endpoint class agreement |
|---|---:|---:|---:|
| Zero change | 14.1849 | 0/7,200 | 3,658/7,200 |
| Local frozen gate (target base, target first-hidden delta) | 1.9694 | 7,044/7,200 | 6,641/7,200 |
| Pooled calibration graph | 2.7802 | 6,864/7,200 | 6,507/7,200 |
| Context-conditioned calibration graph | 2.7542 | 6,863/7,200 | 6,508/7,200 |
| Context-conditioned calibration scalar | 2.6672 | 6,264/7,200 | 7,050/7,200 |
| **Extra companion edge: graph transfer** | **0.9420** | 6,811/7,200 | 7,151/7,200 |
| Extra companion edge: scalar transfer | 4.3164 | 6,300/7,200 | 6,127/7,200 |

The context-conditioned graph reduces pooled error by less than 1% and loses to the local gate on all three folds; it is not a replicated win under the prespecified bar. OR models are an exception in program-level averages: conditional calibration MAE 1.5343 versus local 3.2031. That does not generalize to shape, color or AND.

With access to the actual opposite-context edge, graph-based transport substantially outperforms copying the scalar effect. It reduces aggregate MAE relative to the local model, but sign agreement drops. For AND the local gate still has lower MAE (0.7271 versus 1.0305). The graph is useful given extra paired measurements; do not present it as prediction from the base alone. All cases recur within networks and rectangles, and no independent-sample inference is claimed.

## Decision

Anthropic's distinction between local attribution and mechanism validation is fruitful here: exact accounting has strong numerical evidence while semantically faithful interpretation fails a stronger test. No production model optimization, explanation of an unknown semantic circuit, language-model result or frontier breakthrough is established. The next scientific gate should compare independently specified circuit hypotheses for subsets of paths using a held natural intervention budget and a fidelity/complexity criterion, rather than optimizing a graph to reproduce a scalar already observed.

## Reproduce

Use Python 3.12 with NumPy 2.3.5, ONNX 1.19.1 and ONNX Runtime 1.23.2. No external model, corpus or GPU required.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python semantic_circuit_tracing.py --verify-repeat > tracing.json
gzip -n -9 -c tracing.json > tracing.json.gz
cmp tracing.json.gz results/semantic_circuit_tracing.json.gz
```

Two internal full audit runs and a third separate invocation matched exactly, including the compressed artifact. Existing 11 unit tests passed. [Complete results](../results/semantic_circuit_tracing.json.gz): splits, rectangles, frozen weight hashes, model correctness, trace validation, transport metrics by fold/model/edge and exact attribution-path witnesses.
