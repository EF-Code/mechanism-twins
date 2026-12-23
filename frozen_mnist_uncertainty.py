"""Held-cohort precision measurement uncertainty for the frozen MNIST checkpoint."""
import argparse
import json
import math

import numpy as np

from frozen_mnist_floor import FILES, REGIMES, REVISION, TOLERANCE, fetch, forward, load_mnist, load_weights, margin

SEED = 63241
N = 256
COHORTS = 4
LEVELS = (0., .00001, .0001, .001, .01, .1)
ALPHA = .05


def rank_threshold(scores, alpha=ALPHA):
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if not n or not 0 < alpha < 1 or not np.isfinite(scores).all():
        raise ValueError("invalid calibration inputs")
    if k > n:
        return math.inf
    return max(TOLERANCE, float(np.sort(scores)[k - 1]))


def audit(weights, images, labels, excluded):
    ids = np.setdiff1d(np.arange(len(images)), np.asarray(excluded))
    sample = np.random.default_rng(SEED).permutation(ids)[:2 * N * COHORTS]
    assert len(sample) == len(set(sample)) and not set(sample) & set(excluded)
    rows = []
    for cohort, chunk in enumerate(sample.reshape(COHORTS, 2 * N)):
        x, y = images[chunk], labels[chunk]
        refs = {d: forward(x, weights, "float64", "float64", d) for d in LEVELS}
        for storage, accum in REGIMES:
            shams = {}
            for d in LEVELS:
                z = forward(x, weights, storage, accum, d)
                delta = np.abs(margin(z, y) - margin(refs[d], y))
                assert np.isfinite(delta).all()
                shams[d] = delta
                assert len(delta) == 2 * N
            a = shams[0.][:N]
            for d in LEVELS:
                cal, held = np.split(shams[d], 2)
                methods = {
                    "matched_rank": rank_threshold(cal),
                    "unchanged_rank": rank_threshold(a),
                    "matched_max": max(TOLERANCE, float(cal.max())),
                    "unchanged_max": max(TOLERANCE, float(a.max())),
                    "fixed": TOLERANCE,
                }
                rows.append({
                    "cohort": cohort, "storage": storage, "compute": accum, "darkening_fraction": d,
                    "held_n": N, "held_sham_mean": float(held.mean()), "held_sham_max": float(held.max()),
                    "thresholds": {name: {"threshold": q, "held_exceedances": int((held > q).sum())}
                                   for name, q in methods.items()},
                })
    return {"protocol": "frozen-mnist-uncertainty-v1", "checkpoint_revision": REVISION,
            "file_sha256": {name: digest for name, (_, digest) in FILES.items()},
            "numpy": np.__version__, "alpha": ALPHA, "cohort_size": N, "seed": SEED,
            "excluded_previous_indices": list(excluded),
            "sample_indices": sample.tolist(), "rows": rows}


def self_test():
    # Exact finite sample order; no interpolation and conservative ties.
    assert rank_threshold(np.arange(1., 20.), .05) == 19.
    assert rank_threshold(np.arange(1., 21.), .1) == 19.
    assert rank_threshold(np.ones(20), .1) == 1.
    assert rank_threshold(np.zeros(20), .1) == TOLERANCE
    assert math.isinf(rank_threshold(np.ones(3), .05))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--verify-repeat", action="store_true")
    p.add_argument("--prior-json", default="results/frozen_mnist_floor.json")
    args = p.parse_args()
    self_test()
    if args.self_test:
        print("rank-threshold controls passed")
        return
    with open(args.prior_json, encoding="utf-8") as f:
        prior = json.load(f)
    excluded = prior["calibration_indices"] + prior["held_indices"]
    assert len(excluded) == 512 and len(set(excluded)) == 512
    w = load_weights(fetch("model"))
    x, y = load_mnist(fetch("images"), fetch("labels"))
    result = audit(w, x, y, excluded)
    if args.verify_repeat and result != audit(w, x, y, excluded):
        raise ValueError("repeat audit mismatch")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
