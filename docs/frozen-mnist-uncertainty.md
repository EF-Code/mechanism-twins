# Frozen MNIST calibration uncertainty

Follow-up to the [frozen checkpoint audit](frozen-mnist-floor.md). Same public checkpoint, preprocessing and precision simulation; no weight updates. The experiment measures only identical-input cross-precision discrepancies, not learned mechanisms, model modification, or LLM behavior.

Use four disjoint cohorts of 256 calibration and 256 held MNIST test images, excluding all 512 images in the earlier audit. All 2,048 new image indices and 512 excluded indices are archived. For each cohort, five storage/compute pairs and six prespecified global brightness levels (0, 0.001%, 0.01%, 0.1%, 1%, 10% darkening), compute absolute disagreement of the true-label logit margin with the F64/F64 reference on the same image at the same brightness. All scores are null measurements in this sense.

Compare fixed 1e-6, calibration maximum, and the finite-sample rank threshold: order statistic ceil((n+1)(1-alpha)) at alpha=.05, with an absolute floor 1e-6. Rank threshold follows [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511). Under exchangeability, the rank argument gives a *marginal* bound on the probability of new scores strictly exceeding threshold, not a guarantee on each realized calibration cohort. Contrast thresholds calibrated on matching brightness vs unchanged brightness. Different brightness levels share the same images, so counts across doses are not independent trials.

## Results

Four cohorts pooled, 1,024 held observations per row. F16/F32 null exceedances:

| Darkening | Fixed | Matched rank | Unchanged rank | Matched maximum | Unchanged maximum |
|---|---:|---:|---:|---:|---:|
| 0 | 1024 | 62 | 62 | 7 | 7 |
| 0.001% | 1022 | 64 | 73 | 6 | 9 |
| 0.01% | 1024 | 48 | 2 | 5 | 0 |
| 0.1% | 1021 | 71 | 1 | 5 | 0 |
| 1% | 1024 | 43 | 14 | 2 | 0 |
| 10% | 1024 | 59 | 30 | 11 | 1 |

The observed matched rank rate spans 4.2–6.9% in these cohorts; nominal 5% is not guaranteed per realized sample. Calibration on unchanged images yields lower exceedances at some doses and higher at 0.001%, so thresholds aren't interchangeable across brightness conditions. The apparently conservative threshold is not evidence of sensitivity or superior measurement. Even the maximum threshold misses some new null scores. F32/F32 matched rank counts are 35–58 per 1024; F32 storage/F64 compute is largely bounded by the fixed 1e-6 floor; F64/F64 had no exceedances in any condition. Full per-cohort thresholds, mean/max sham errors, and counts for all 120 condition/cohort rows are archived.

## Reproduce

Python 3.10+, NumPy; checkpoint and public test inputs downloaded and SHA-256 verified by prior audit loader.

```sh
python frozen_mnist_uncertainty.py --self-test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python frozen_mnist_uncertainty.py --verify-repeat > results/frozen_mnist_uncertainty.json
```

Self-test verifies finite-sample ranks, ties, floor and insufficient calibration size. Full run and repeat produced identical JSON on the CPU; repeated independent invocations also each passed the repeat equality check. No independent hardware, model, or task replication. No positive-contrast sensitivity or intervention effect estimated by this measurement-only follow-up.
