"""Conditional open-set tests for the blinded Mechanism Twins fixture."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from blind_discrimination import (
    FAMILIES, NOISE_SD, PAIR_ANGLES, POOL_SIZE, SLOTS, WIDTH,
    active_order, draw_patch_effects, interval, rank_losses, reject_all,
)

BUDGETS = (4, 8, 16, 32, 64)
ALPHA = .05
NULL_DRAWS = 399
METHODS = ("chi_squared", "conditional_residual", "conditional_in_plane")
CASES = ("listed", "near_absent", "far_absent", "listed_wrong_noise_sd",
         "listed_off_plane_bias")


def geometry(candidate):
    """Affine span inferred from observed signatures, not latent axes."""
    differences = candidate - candidate[:, :1]
    mean_difference = differences.mean(axis=1)
    center = candidate[:, 0] + mean_difference
    u, s, _ = np.linalg.svd(differences - mean_difference[:, None], full_matrices=False)
    rank = (s > s[0] * max(candidate.shape) * np.finfo(s.dtype).eps).sum()
    return center, u[:, :rank]


def scores(candidate, response, center, basis):
    """Return best discrete residual and its in-plane component."""
    residual = response[..., None] - candidate
    best = np.square(residual).sum(axis=-2).min(axis=-1)
    centered_candidates = basis.T @ (candidate - center[:, None])
    projected = (response - center) @ basis
    in_plane = np.square(projected[..., None] - centered_candidates).sum(axis=-2).min(axis=-1)
    return np.stack((best, in_plane), axis=-1)


def composite_p(observed, null):
    """The union null holds if any anonymous candidate explains the data."""
    p = (1 + (null[:, :, None, :] >= observed[None, None, :, :]).sum(axis=1)) / (1 + null.shape[1])
    return p.max(axis=0)


def trial(seed, family, draws):
    structural, patches, measurement, reference = [
        np.random.default_rng(s) for s in seed.spawn(4)]
    rotation = np.linalg.qr(structural.normal(size=(WIDTH, WIDTH)))[0]
    order = structural.permutation(SLOTS)
    shift = structural.uniform(-np.pi, np.pi)
    angles = (PAIR_ANGLES + shift)[order]
    slot = int(structural.integers(SLOTS))
    low = angles[slot] - .08 * (order[slot] % 2)
    # Choose the side independently; neither candidate IDs nor family labels
    # enter the calibrated tests. Both alternatives are on the same side.
    side = int(structural.integers(2))
    missing = (low - .09, low - .60) if side == 0 else (low + .17, low + .68)
    pool = draw_patch_effects(patches, rotation, family, np.r_[angles, missing], POOL_SIZE)
    columns = pool[:, :SLOTS]
    acquisition = active_order(columns, max(BUDGETS))
    noise = measurement.normal(0, NOISE_SD, POOL_SIZE)
    bias = measurement.normal(size=POOL_SIZE)
    # Common random numbers across candidate nulls do not change any one null
    # distribution. Null reference noise is independent of test measurement.
    sim = reference.normal(0, NOISE_SD, (draws, POOL_SIZE))
    result = []
    for budget in BUDGETS:
        ids = acquisition[:budget]
        x = columns[ids]
        center, basis = geometry(x)
        off_plane = bias[ids] - ((bias[ids] @ basis) @ basis.T)
        off_plane *= .12 * np.sqrt(budget) / max(np.linalg.norm(off_plane), 1e-12)
        y = pool[ids][:, [slot, SLOTS, SLOTS + 1, slot, slot]].T + noise[ids]
        y[3] += .35 * noise[ids]  # stress test: actual SD is 35% higher
        y[4] += off_plane        # stress test: structured prediction error
        null = scores(x, x.T[:, None, :] + sim[None, :, ids], center, basis)
        p = composite_p(scores(x, y, center, basis), null)
        baseline = [reject_all(rank_losses(x, v), budget, ALPHA) for v in y]
        result.append(np.column_stack((baseline, p <= ALPHA)))
    return np.stack(result)


def run(root, replicates, draws):
    if replicates < 8 or draws < 19:
        raise ValueError("need at least 8 targets and 19 null draws")
    report = {}
    for family, seed in zip(FAMILIES, np.random.SeedSequence(root).spawn(len(FAMILIES))):
        seeds = seed.spawn(replicates + 1)
        rows = np.stack([trial(s, family, draws) for s in seeds[:-1]])
        boot = np.random.default_rng(seeds[-1]).integers(replicates, size=(2000, replicates))
        by_budget = {}
        for k, budget in enumerate(BUDGETS):
            metrics = {}
            for c, case in enumerate(CASES):
                matrix = rows[:, k, c, :].astype(float)
                records = {m: matrix[:, i] for i, m in enumerate(METHODS)}
                records["in_plane_minus_chi_squared"] = matrix[:, 2] - matrix[:, 0]
                records["in_plane_minus_conditional_residual"] = matrix[:, 2] - matrix[:, 1]
                metrics[case] = {m: {"mean": float(v.mean()), "95pct": interval(v[boot].mean(1))}
                                 for m, v in records.items()}
            by_budget[budget] = metrics
        report[family] = by_budget
    return {"protocol": "blind-twin-near-absence-v1", "root_seed": root,
            "targets_per_family": replicates, "candidate_count": SLOTS, "alpha": ALPHA,
            "conditional_mc_null_draws_per_candidate": draws, "assumed_noise_sd": NOISE_SD,
            "nearest_angular_gaps": [.09, .60], "numpy": np.__version__,
            "uncertainty_unit": "independent synthetic target; paired percentile bootstrap",
            "by_family": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=300)
    parser.add_argument("--null-draws", type=int, default=NULL_DRAWS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.replicates, args.null_draws)
    report["source_sha256"] = {
        source.name: hashlib.sha256(source.read_bytes()).hexdigest()
        for source in (Path(__file__), Path(__file__).with_name("blind_discrimination.py"))
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
