"""Frozen linear controls for a storage-precision measurement floor.

This is a synthetic numerical diagnostic, not a trained-model measurement.
The dot product accumulates in float64 after quantizing activations and weights.
"""
import argparse
import json

import numpy as np

DIM = 16
N_CONTEXTS = 64
CALIBRATION = tuple(range(2201, 2217))
HELD = tuple(range(5201, 5217))
PRECISIONS = ("float64", "float32", "float16")
SCALES = (1., 32., 1024.)
DOSES = (.0625, .25, 1.)
COEFFS = ((1., 0.), (0., 1.), (.8, .2))
FIXED_TOLERANCE = 1e-6


def encoded(z, basis, scale):
    return (z * scale) @ basis


def logits(h, weight, dtype):
    # Isolate rounding of stored operands; do not claim native half-precision
    # multiplication, accumulator behavior, or accelerator reproducibility.
    return h.astype(dtype).astype(np.float64) @ weight.astype(dtype).astype(np.float64)


def frozen_effects(seed, gain, precision):
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.standard_normal((DIM, DIM)))
    z = rng.choice((-1., 1.), size=(N_CONTEXTS, DIM))
    z[:, 1] = z[:, 0]
    scale = np.ones(DIM)
    scale[2:] = gain
    h = encoded(z, basis, scale)
    dtype = np.dtype(precision)
    null, positive, truth = [], [], []
    for coeff in COEFFS:
        beta = np.zeros(DIM)
        beta[:2] = coeff
        weight = basis.T @ (beta / scale)
        before = logits(h, weight, dtype)
        # Same observed behavior for all three designed circuits on this grid.
        reference = z @ beta
        assert np.array_equal(reference, z[:, 0])
        # Nuisance-only sham: known zero effect, but a changed stored tensor.
        sham = z.copy()
        sham[:, 2:] *= -1
        null.extend(logits(encoded(sham, basis, scale), weight, dtype) - before)
        # Identity-repeat is a distinct negative control and should be exact.
        assert np.array_equal(logits(h, weight, dtype), before)
        for pos in (0, 1):
            for dose in DOSES:
                patched = z.copy()
                patched[:, pos] *= 1 - 2 * dose
                delta = logits(encoded(patched, basis, scale), weight, dtype) - before
                expected = -2 * dose * z[:, pos] * beta[pos]
                if beta[pos] == 0:
                    null.extend(delta)
                else:
                    positive.extend(delta)
                    truth.extend(expected)
    return np.asarray(null), np.asarray(positive), np.asarray(truth)


def score(null, measured, truth, threshold):
    calls = np.abs(measured) > threshold
    signed = np.sign(measured) == np.sign(truth)
    return {
        "null_false_alarms": int(np.count_nonzero(np.abs(null) > threshold)),
        "null_count": len(null),
        "positive_detected_correct_sign": int(np.count_nonzero(calls & signed)),
        "positive_wrong_sign": int(np.count_nonzero(calls & ~signed)),
        "positive_count": len(truth),
    }


def run(calibration=CALIBRATION, held=HELD):
    if not calibration or not held or len(set(calibration + held)) != len(calibration + held):
        raise ValueError("calibration and held seeds must be nonempty and disjoint")
    rows = []
    for gain in SCALES:
        for precision in PRECISIONS:
            calibration_rows = [frozen_effects(seed, gain, precision) for seed in calibration]
            threshold = max(FIXED_TOLERANCE, max(float(np.max(np.abs(n))) for n, _, _ in calibration_rows))
            held_rows = [frozen_effects(seed, gain, precision) for seed in held]
            null, measured, truth = (np.concatenate(parts) for parts in zip(*held_rows))
            if not all(np.isfinite(x).all() for x in (null, measured, truth)):
                raise ValueError("non-finite observation")
            seed_summaries = [
                {"seed": seed, "max_null_abs": float(np.max(np.abs(n))),
                 **score(n, m, t, threshold)}
                for seed, (n, m, t) in zip(held, held_rows)
            ]
            rows.append({
                "nuisance_scale": gain, "storage_precision": precision,
                "calibrated_threshold": threshold,
                "held_max_null_abs": float(np.max(np.abs(null))),
                "held_effect_mae": float(np.mean(np.abs(measured - truth))),
                "fixed": score(null, measured, truth, FIXED_TOLERANCE),
                "calibrated": score(null, measured, truth, threshold),
                "held_seeds": seed_summaries,
            })
    return {
        "protocol": "mechanism-twins-storage-floor-v1",
        "numpy": np.__version__, "accumulator": "float64",
        "calibration_seeds": list(calibration), "held_seeds": list(held),
        "contexts_per_seed": N_CONTEXTS, "dimension": DIM,
        "fixed_tolerance": FIXED_TOLERANCE, "rows": rows,
    }


def self_test():
    # Independently verify the designed effect for all precision-64 controls.
    n, m, t = frozen_effects(947, 1024., "float64")
    assert len(n) == 576 and len(m) == len(t) == 768
    assert np.max(np.abs(n)) < 1e-10
    assert np.max(np.abs(m - t)) < 1e-10
    assert set(np.unique(np.abs(t))) == {.025, .1, .125, .4, .5, 1.6, 2.0}
    assert score(np.array([0., .2]), np.array([.2, -.2, -.01]),
                 np.array([.2, .2, -.01]), .1) == {
        "null_false_alarms": 1, "null_count": 2,
        "positive_detected_correct_sign": 1, "positive_wrong_sign": 1,
        "positive_count": 3,
    }
    try:
        run((1,), (1,))
    except ValueError:
        pass
    else:
        raise AssertionError("seed leakage")
    small = run((1,), (2,))
    for row in small["rows"]:
        assert row["calibrated_threshold"] >= FIXED_TOLERANCE
        assert row["fixed"]["null_count"] == 576
        assert row["fixed"]["positive_count"] == 768
        assert row["calibrated"]["null_false_alarms"] <= row["fixed"]["null_false_alarms"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("storage-floor controls passed")
    else:
        print(json.dumps(run(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
