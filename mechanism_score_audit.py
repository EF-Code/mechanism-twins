"""Compare rounding before versus after blinded least-squares scoring."""
import argparse
import json
from pathlib import Path

import numpy as np

from blind_discrimination import (
    FAMILIES, NOISE_SD, PAIR_ANGLES, POOL_SIZE, SLOTS, WIDTH,
    active_order, draw_patch_effects, rank_losses, reject_all,
)

BUDGETS = (4, 16, 32)
CASES = ("listed", "near_absent", "far_absent")


def fp16(values):
    with np.errstate(over="ignore", invalid="ignore"):
        return np.asarray(values, dtype=np.float16)


def first_rejected_loss(budget):
    """Find the first nonnegative FP32 loss the existing test rejects."""
    lo, hi = 0, int(np.float32(100).view(np.uint32))
    if not reject_all(np.array([100.]), budget):
        raise ValueError("threshold is outside search range")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        value = np.uint32(mid).view(np.float32)
        if reject_all(np.array([value]), budget):
            hi = mid
        else:
            lo = mid
    return np.uint32(hi).view(np.float32)


def cached_decision(losses, threshold):
    """Return (winner, reject); None means replay that decision in FP32.

    Only supports the exact argmin, not a tolerance-based tie group.
    The cache must round the completed reference scores exactly once.
    """
    a = np.asarray(losses)
    limit = fp16(threshold)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        return None, None
    slot = int(a.argmin())
    best = a[slot]
    winner = slot if np.count_nonzero(a == best) == 1 else None
    reject = bool(best > limit) if np.isfinite(limit) and best != limit else None
    return winner, reject


def compare(predicted, observed, budget, threshold):
    predicted, observed = [np.asarray(x, dtype=np.float32) for x in (predicted, observed)]
    exact = rank_losses(predicted, observed)
    early = rank_losses(fp16(predicted).astype(np.float32), fp16(observed).astype(np.float32))
    winner = int(exact.argmin())
    rejected = reject_all(exact, budget)
    if rejected != bool(exact.min() >= threshold):
        raise AssertionError("FP32 cutoff and original rejection test disagree")
    late_winner, late_reject = cached_decision(fp16(exact), threshold)
    return dict(
        early_winner_changes=int(early.argmin() != winner),
        early_reject_changes=int(reject_all(early, budget) != rejected),
        late_winner_replay=int(late_winner is None),
        late_reject_replay=int(late_reject is None),
        late_either_replay=int(late_winner is None or late_reject is None),
        late_wrong_accepted_winner=int(late_winner is not None and late_winner != winner),
        late_wrong_accepted_reject=int(late_reject is not None and late_reject != rejected),
    )


def trial(seed, family, thresholds):
    structural, patch_rng, noise_rng = [np.random.default_rng(x) for x in seed.spawn(3)]
    rotation = np.linalg.qr(structural.normal(size=(WIDTH, WIDTH)))[0]
    perm = structural.permutation(SLOTS)
    angles = (PAIR_ANGLES + structural.uniform(-np.pi, np.pi))[perm]
    slot = int(structural.integers(SLOTS))
    anchor = angles[slot] - .08 * (perm[slot] % 2)
    pool = draw_patch_effects(patch_rng, rotation, family, np.r_[angles, anchor+.17, anchor+.68],
                              POOL_SIZE)
    candidates = pool[:, :SLOTS]
    # Freeze acquisition before changing storage; use the same measurements in each arm.
    order = active_order(candidates, max(BUDGETS))
    noise = noise_rng.normal(0, NOISE_SD, POOL_SIZE)
    for k in BUDGETS:
        ids = order[:k]
        for case, column in zip(CASES, (slot, SLOTS, SLOTS + 1)):
            yield k, case, compare(candidates[ids], (pool[:, column] + noise)[ids], k,
                                   thresholds[k])


def run(roots, replicates):
    thresholds = {k: first_rejected_loss(k) for k in BUDGETS}
    report = {}
    for root in roots:
        rows = {}
        for family, seed in zip(FAMILIES, np.random.SeedSequence(root).spawn(len(FAMILIES))):
            for s in seed.spawn(replicates):
                for k, case, outcome in trial(s, family, thresholds):
                    row = rows.setdefault(f"{family}/{k}/{case}", {"n": 0})
                    row["n"] += 1
                    for name, count in outcome.items():
                        row[name] = row.get(name, 0) + count
        report[root] = rows
    return dict(protocol="fp16-mechanism-score-v1", numpy=np.__version__,
                roots=roots, targets_per_family_per_root=replicates,
                first_rejected_fp32={k: float(t) for k, t in thresholds.items()}, results=report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--roots", nargs="+", type=int, default=[174202, 210799])
    cli.add_argument("--replicates", type=int, default=300)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.write_text(json.dumps(run(args.roots, args.replicates), indent=2) + "\n")
