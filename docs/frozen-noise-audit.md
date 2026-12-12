# Do shams track measurement error on frozen BERT-Tiny?

The [synthetic calibration study](noise-calibration.md) showed why the sham and identifying measurements must have comparable errors. Here we check a frozen pretrained model, holding the number of live patch slots at 32. No weights are updated and no extra identifying slots are introduced. This is a new frozen-model audit, not a transfer of the synthetic candidate library.

## Checkpoint and measurements

The checkpoint is Google's [two-layer uncased BERT-Tiny](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f), with model SHA-256 `7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414`. The CLI verifies the weights and vocabulary hashes before inference. It uses a minimal two-layer NumPy/SciPy CPU forward with inference semantics, no dropout, and the checkpoint's tied masked-language-model head. It is not a parity test for other BERT implementations or devices.

Four subject words cross eight fixed adjective pairs. A probe reads the positive-minus-negative logit contrast at [MASK] in a sentence such as “the movie was good. it was [MASK].” Each identifying patch replaces one adjective hidden vector after block one with its opposite-adjective donor in the same context. There are two controls: copy the recipient vector back to itself, or take the *same adjective token* from a donor whose subject word changes. The second control traverses the same capture-and-patch path with a nontrivial change. Its true effect need not be zero.

Repeat the full suite eight times per setting. FP32 is the uncompressed reference; FP16 and BF16 settings round the recipient activation and donor vector through the specified storage representation before resuming the same FP32 computation. This is an actual numerical perturbation with deterministic rounding, not injected Gaussian noise and not evidence about run-to-run variance on other hardware.

## Results

All repeated measurements were exactly equal within each setting. Under FP32 the effect RMS was 0 for identity controls, 0.00317 logits for context controls, and 0.03547 logits for live patches. Identical repeats show repeatability on this backend; they do not establish comparable nonzero variance.

| Activation storage | Identity error RMS | Context-control error RMS | Live error RMS | Live minus context, paired 95% bootstrap interval |
|---|---:|---:|---:|---:|
| FP16 | 0 | 0.0000133 | 0.0000208 | 0.0000075 [−0.0000011, 0.0000151] |
| BF16 | 0 | 0.0001516 | 0.0001900 | 0.0000384 [−0.0000563, 0.0001230] |

Errors are changes in **patch effects** relative to the uncompressed FP32 path. Identity shams are blind to this error by construction: the baseline and the patched activation are the same after storage. Nontrivial context controls see errors of the same order of magnitude as live patches, but the intervals do not establish equivalence. The bootstrap resamples paired cells from the fixed subject/word grid, which reuses subjects and words; intervals are descriptive, not a population estimate over prompts or networks.

As a secondary scale check, BF16 error was 4.8% of the context-control effect RMS and 0.54% of the live-effect RMS. FP16 errors were 0.42% and 0.059%, respectively. These ratios compare aggregate RMS values; they do not bound relative error for individual small effects.

Keep exact identity shams as a wiring check. For storage error, measure both live and nontrivial control patches against a common FP32 reference rather than turn a zero identity variance into a rejection threshold. This audit does not support adding identifying patches or importing a common Gaussian variance estimate to an arbitrary deployment.

The [score-blind matching follow-up](matched-storage-controls.md) compares natural and norm-scaled controls on a disjoint 32-slot grid.

## Reproduce

Download `model.safetensors` and `vocab.txt` from the pinned revision above. On a CPU environment with NumPy and SciPy:

```sh
python -m unittest -v
OPENBLAS_NUM_THREADS=1 python frozen_noise_audit.py \
  --weights model.safetensors --vocab vocab.txt --output frozen_noise_audit.json
```

[Machine-readable results](../results/frozen_noise_audit.json) include paired errors for every probe and the checkpoint hashes.
