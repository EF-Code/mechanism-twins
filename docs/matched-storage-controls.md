# Does matching activation displacement improve storage-error controls?

The [frozen BERT-Tiny audit](frozen-noise-audit.md) found that identity shams missed actual storage errors, while same-token context donors produced errors of the same order as live patches. This follow-up tests whether matching the activation displacement makes those controls more representative. It uses the same pinned checkpoint and patch site, no training, and the same budget of 32 live slots on a disjoint four-subject by eight-adjective-pair grid. The previous and new grids are not pooled.

## Design

The live donor changes the adjective; ordinary context controls retain the adjective and substitute the next subject in the held-out grid. For a matched context control, choose among 12 other subject contexts by minimizing the absolute log ratio of the candidate's activation displacement norm to the live norm. One additional, explicitly artificial control scales that selected direction to exactly the live norm. Donor selection and scaling use only block-one FP32 activations, never the masked-token readout or precision-error outcomes. All controls and live slots use the same insertion point and processing path. Identity remains a wiring check.

Compute FP16- and BF16-storage perturbations by rounding stored activations, then resuming unchanged FP32 inference. These are deterministic errors relative to the FP32-storage path, not random measurement variance. For a practical screen, require the full descriptive 95% interval of the control/live error RMS ratio to fit in 0.75–1.33 in both formats. Crossed bootstrap draws independently resample subject rows and adjective columns while preserving condition pairing. With four subjects and eight word pairs from a fixed grid, intervals describe sensitivity to this grid; they are not population equivalence tests.

## Results

| Control | Median displacement relative to live | FP16 control/live error RMS ratio [95%] | BF16 ratio [95%] |
|---|---:|---:|---:|
| Identity | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Ordinary context | 0.27 | 1.03 [0.63, 1.66] | 1.05 [0.68, 1.41] |
| Nearest actual context | 0.37 | 1.28 [0.96, 1.77] | 0.79 [0.55, 1.20] |
| Norm-scaled context | 1.00 | 1.48 [0.86, 2.48] | 1.49 [0.91, 2.09] |

Live storage-error RMS was 0.0000187 logits for FP16 and 0.0001792 for BF16. No control passed the screen. Ordinary context had the closest point estimates in both formats, despite the smallest nonzero displacement. The closest actual context donor still fell far short of the live displacement. Forcing exact norm matching pushed the error RMS about 48–49% above live. The matched and scaled directions had median cosine about −0.054 with live: matching norm did not match direction. This audit does not identify what causes the remaining mismatch. It shows that the displacement norm alone is not a sufficient control-selection criterion.

Continue to measure live precision errors against FP32 directly. The ordinary contextual control remains useful for checking that the capture-to-insertion path can reveal errors, but does not justify substituting one common noise scale or increasing the identifying-patch budget.

## Reproduce

Use the pinned safetensors and vocabulary from the [prerequisite audit](frozen-noise-audit.md):

```sh
python -m unittest -v
OPENBLAS_NUM_THREADS=1 python matched_storage_controls.py --weights model.safetensors --vocab vocab.txt --output matched_storage_controls.json
```

[Machine-readable results](../results/matched_storage_controls.json) include selected donors, all effects, activation distances and crossed resampling summaries.
