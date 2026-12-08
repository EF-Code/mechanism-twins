# Periodic-kernel comparison

The [joint Fourier audit](joint-fourier.md) found more exact shifts than PCA interpolation, but no improvement in average circular error. This experiment replaces interpolation with a tuned rank-four periodic competitor and gives both methods the same fit and validation identities.

## Protocol

Train twelve fresh models, six each at moduli 23 and 31, using root seeds 733 and 1429. Include all twelve fits; eight reached exact full-grid accuracy and four did not. The transformers train on full arithmetic grids. The holdout applies to the activation predictors, not the transformer training examples.

For each model and operand position, center and scale the concatenated key/value coordinates using fit identities. Select each method on the same validation reconstruction loss, from exactly twelve predeclared configurations:

- **Fourier:** use four columns from two sine/cosine pairs. Consider the first twelve frequency pairs ordered by increasing sum, with ties resolved lexicographically, and fit by least squares.
- **Periodic kernel:** use the squared-exponential kernel on the circle, retaining the four leading empirical components of the centered fit kernel. Evaluate four lengths crossed with three ridge penalties. The kernel is itself periodic; this tests the advantage of an explicit two-frequency parameterization, not periodicity versus its absence.

Neither method reads held activation vectors to construct edits. Predict the displacement from the old to the shifted operand identity and replay both key and value changes, recomputing attention. For the matched comparison, independently attenuate each key and value block to the smaller norm of the two proposals. Report that common scale and the fixed 25% and 50% doses, plus native unscaled proposals. The matched scale can depend on both methods, so the unmatched data are also important. Matching controls the magnitude presented to the model, not the candidate generators' parameterization or the geometry after per-block rescaling.

The primary offsets are ±1, ±3 and ±5 (8,756 probes). Separately report ±2 and ±4 (7,416 probes) using the same held identities and fits, not an independent model replication. Count paired wins at the model level; repeated operands and shifts are not independent.

## Results

| Edit | Primary exact shift | Primary mean circular error | Additional-offset exact shift |
|---|---:|---:|---:|
| Unchanged | 0.27% | 3.219 | 0.07% |
| Full key/value replay | 96.00% | 0.261 | 97.02% |
| Fourier, native scale | 12.33% | 4.403 | 7.75% |
| Kernel, native scale | 7.73% | 3.005 | 4.11% |
| Fourier, matched 25% dose | 0.54% | 3.152 | 0.07% |
| Kernel, matched 25% dose | 0.55% | 3.154 | 0.07% |
| Fourier, matched 50% dose | 1.64% | 3.081 | 0.16% |
| Kernel, matched 50% dose | 1.66% | 3.081 | 0.16% |
| Fourier, matched 100% dose | 7.89% | 3.003 | 3.78% |
| Kernel, matched 100% dose | 7.78% | 3.002 | 4.10% |

Fourier's native edit had more exact primary shifts in all twelve models, but worse mean circular error in eleven. At the main matched dose it won on primary exact rate in five models, tied in four and lost in three; on additional offsets, it won in none, tied in ten and lost in two. The small pooled primary edge also reversed when descriptively restricting to the eight perfect-grid fits (Fourier 9.83%, kernel 9.96%). Retaining the imperfect fits makes the task-reliability limit visible: their full-replay accuracy is not 100%, even though manual replay matched the direct donor logits to within 0.000079.

Fourier does not show a stable advantage at matched size. The larger native exact-hit rate comes with appreciably larger errors elsewhere. These results are from twelve fits and one small attention architecture; they neither isolate a circuit nor exclude an advantage under a different intervention design. The next diagnostic is to calibrate each method against a common fit-derived scale that is independent of its competitor and to measure whether edit magnitude, direction, or attention changes explain the native trade-off.

## Reproduction

Run the [CPU notebook](../notebooks/periodic_kernel.ipynb), or from a checkout with NumPy and PyTorch:

```sh
python periodic_kernel.py --seed 733 --output periodic-733.json
python periodic_kernel.py --seed 1429 --output periodic-1429.json
```

[Summary data](../results/periodic_kernel_summary.json) · [Colab run records](../results/periodic_kernel_colab.json.gz)
