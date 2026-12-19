# Frozen polarity bridge: BERT-Tiny and BERT-Base

This pilot asks whether a frozen scalar state reversal can mediate a contextual adjective edit across two pretrained sizes of the **same** BERT family. Different host-specific interfaces were fit with closed-form least squares; neither checkpoint nor the shared reversal was trained. This is a controlled graft, not evidence of a naturally occurring polarity mechanism.

The encoder maps the adjective-token activation after block 1 into a scalar using polarity labels on 48 fit contexts. The shared edit is the bounded reversal delta `-2*tanh(z)`; a fitted host decoder lifts the scalar into the native residual width. There are 72 held-out ordered edits per host, with disjoint subject nouns and adjective identities. The objective is to reproduce the effect of replacing that one site with its counterfactual donor activation in FP32, not to imitate the independently run donor prompt. The readout is the logit margin between the two adjectives at a later mask token.

Controls: no edit, full FP32 donor patch, same-size fitted linear reversal, the linear reversal at the **same per-example residual displacement norm** as the shared module, and shuffled held-out shared states. Collateral drift is RMS across the other 30,520 vocabulary logits relative to unedited FP32 or the FP32 donor replay. A flip is scored only when it crosses zero strictly, and reference-eligible/extra flips are separate.

| Model | Arm | Eligible flips recovered | Effect sign matches | Target effect MAE | Unrelated RMS vs unedited FP32 | Unrelated RMS vs FP32 donor |
|---|---|---:|---:|---:|---:|---:|
| Tiny | No edit | 0/0 | 0/72 | 0.02367 | 0 | 0.01796 |
| Tiny | Shared | 0/0 | 51/72 | 0.02203 | 0.00515 | 0.01848 |
| Tiny | Linear | 0/0 | 51/72 | 0.02199 | 0.00488 | 0.01839 |
| Tiny | Linear, norm matched | 0/0 | 51/72 | 0.02204 | 0.00516 | 0.01849 |
| Tiny | Shuffled state | 0/0 | 35/72 | 0.02461 | 0.00559 | 0.01853 |
| Base | No edit | 0/49 | 0/72 | 4.55326 | 0 | 0.99285 |
| Base | Shared | 6/49 | 60/72 | 3.99588 | 0.25215 | 0.90698 |
| Base | Linear | 5/49 | 59/72 | 4.14123 | 0.19605 | 0.92446 |
| Base | Linear, norm matched | 6/49 | 60/72 | 3.99583 | 0.25210 | 0.90699 |
| Base | Shuffled state | 3/49 | 44/72 | 4.42564 | 0.17698 | 0.98239 |

The shuffled Base arm also caused two extra flips; both learned reversals and the norm-matched linear arm caused none. Crucially, Base's apparent gain over the linear control disappears when displacement is matched. Tiny's full donor never flips the margin in this split, so no Tiny flip transfer can be inferred; the edit tracks the reference direction but worsens collateral discrepancy versus leaving the input unchanged. The experiment does not establish a nonlinear advantage or transplant portability across model families. Norm matching shares per-example magnitude by design; it is a diagnostic control and not an independent policy. The prompt split is a small pilot, with reciprocal edits not independent observations.

## Reproduction

Use Python 3.10+, NumPy and SciPy, on CPU. Download the pinned safetensors and common vocabulary through the public Hugging Face URLs; the CLI checks both weight hashes and the vocabulary hash. See the JSON report for all held rows and margins.

```sh
tiny=https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/30b0a37ccaaa32f332884b96992754e246e48c5f
base=https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594
curl -fL "$tiny/model.safetensors" -o tiny.safetensors
curl -fL "$base/model.safetensors" -o base.safetensors
curl -fL "$tiny/vocab.txt" -o vocab.txt
python -m unittest -v test_frozen_polarity_bridge
OPENBLAS_NUM_THREADS=4 python frozen_polarity_bridge.py --tiny tiny.safetensors --base base.safetensors --vocab vocab.txt --output bridge-report.json
```

The new Tiny reader also matched the prior standalone FP32 reader on a 12-prompt parity check (maximum candidate-margin discrepancy 0.00000287). A separate Hugging Face runtime parity check for Base was not performed.
