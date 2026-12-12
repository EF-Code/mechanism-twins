"""Independent sham calibration at a fixed identifying-patch budget."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from blind_discrimination import (FAMILIES, NOISE_SD, PAIR_ANGLES, POOL_SIZE, SLOTS,
                                  WIDTH, active_order, draw_patch_effects, interval)
from near_absence import ALPHA, geometry, scores

BUDGET, SHAM_READS, SHIFT = 32, 17, 1.35
REGIMES = ("nominal", "shifted_matched_sham", "shifted_stale_sham")
CASES = ("listed", "near_absent")
METHODS = ("fixed_nominal", "sham_plugin", "sham_studentized", "oracle_scale")


def sham_variance(repeats):
    """Estimate variance within one repeated sham of unknown fixed mean."""
    if len(repeats) < 2:
        raise ValueError("need at least two sham readings")
    estimate = float(np.var(repeats, ddof=1))
    if not np.isfinite(estimate) or estimate <= 0:
        raise ValueError("sham variance must be positive and finite")
    return estimate, len(repeats) - 1


def log_tail(q, variance, df=None):
    """Rank-two chi-square tail or exact independent estimated-scale tail."""
    s = np.asarray(q) / variance
    if df is None:
        return -.5 * s
    if df < 1:
        raise ValueError("positive degrees of freedom required")
    return (-.5 * df) * np.log1p(s / df)


def trial(seed, family):
    structural, patches, obs_rng, sham_rng = [
        np.random.default_rng(s) for s in seed.spawn(4)]
    rotation = np.linalg.qr(structural.normal(size=(WIDTH, WIDTH)))[0]
    order = structural.permutation(SLOTS)
    angles = (PAIR_ANGLES + structural.uniform(-np.pi, np.pi))[order]
    slot = int(structural.integers(SLOTS))
    low = angles[slot] - .08 * (order[slot] % 2)
    missing = low - .09 if int(structural.integers(2)) == 0 else low + .17
    pool = draw_patch_effects(patches, rotation, family, np.r_[angles, missing], POOL_SIZE)
    ids = active_order(pool[:, :SLOTS], BUDGET)
    x = pool[ids, :SLOTS]
    center, plane = geometry(x)
    if plane.shape[1] != 2:
        return np.zeros((len(REGIMES), len(CASES), len(METHODS)), dtype=bool), True
    effects = pool[ids][:, [slot, SLOTS]].T
    noise = obs_rng.normal(size=BUDGET)
    sham_noise = sham_rng.normal(size=SHAM_READS)
    baseline = structural.normal()
    result = []
    for shift, sham_shift in ((1., 1.), (SHIFT, SHIFT), (SHIFT, 1.)):
        variance, df = sham_variance(baseline + NOISE_SD * sham_shift * sham_noise)
        observed = effects + (NOISE_SD * shift) * noise
        nearest = scores(x, observed, center, plane)[:, 1]
        logp = (log_tail(nearest, NOISE_SD ** 2), log_tail(nearest, variance),
                log_tail(nearest, variance, df), log_tail(nearest, (NOISE_SD * shift) ** 2))
        result.append(np.column_stack(logp) <= np.log(ALPHA))
    return np.stack(result), False


def run(root, replicates):
    if replicates < 8:
        raise ValueError("need at least eight targets per family")
    report, excluded = {}, {}
    for family, seed in zip(FAMILIES, np.random.SeedSequence(root).spawn(len(FAMILIES))):
        seeds = seed.spawn(replicates + 1)
        outcomes, degenerate = zip(*(trial(s, family) for s in seeds[:-1]))
        a = np.asarray(outcomes, dtype=float)
        excluded[family] = int(sum(degenerate))
        boot = np.random.default_rng(seeds[-1]).integers(replicates, size=(2000, replicates))
        report[family] = {}
        for j, regime in enumerate(REGIMES):
            for k, case in enumerate(CASES):
                m = a[:, j, k, :]
                v = {method: m[:, i] for i, method in enumerate(METHODS)}
                v["studentized_minus_fixed"] = m[:, 2] - m[:, 0]
                v["studentized_minus_plugin"] = m[:, 2] - m[:, 1]
                report[family][f"{regime}_{case}"] = {
                    key: {"mean": float(y.mean()), "95pct": interval(y[boot].mean(1))}
                    for key, y in v.items()}
    return {"protocol": "blind-twin-sham-scale-v1", "root_seed": root,
            "targets_per_family": replicates, "identifying_patches": BUDGET,
            "extra_sham_readings": SHAM_READS, "sham_variance_df": SHAM_READS - 1,
            "shifted_sd_multiplier": SHIFT, "alpha": ALPHA, "numpy": np.__version__,
            "degenerate_designs_counted_as_no_rejection": excluded,
            "near_absence_gap_radians": .09,
            "uncertainty_unit": "independent synthetic target; paired percentile bootstrap",
            "by_family": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=int)
    parser.add_argument("--replicates", default=600, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = run(args.root, args.replicates)
    path = Path(__file__)
    report["source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (path, path.with_name("near_absence.py"), path.with_name("blind_discrimination.py"))
    }
    args.output.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
