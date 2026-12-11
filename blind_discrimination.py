"""Blind identification of observationally equivalent synthetic mechanisms.

The scorer sees candidate response signatures and calibration measurements,
never the generating slot, latent axes, mechanism family, or query outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

FAMILIES = ("direct", "context_modulated", "gated_interaction")
HELD_OUT_FAMILY = "gated_interaction"
BUDGETS = (0, 4, 8, 16, 32)
POOL_SIZE = 192
QUERY_SIZE = 128
WIDTH = 6
PAIR_ANGLES = np.array([0., .08, 2.1, 2.18, 4.2, 4.28])
SLOTS = len(PAIR_ANGLES)
NOISE_SD = .12
METHODS = ("random_rmse", "active_rmse", "active_sign")


def latent_examples(rng, n):
    y = rng.choice([-1., 1.], n)
    context = rng.normal(size=(n, WIDTH - 2))
    return np.column_stack((y, y, context))


def signatures(x, family, angles):
    """All six scores are identical whenever the rule and proxy agree."""
    rule, proxy, u, v, w, _ = x.T
    d, base = (rule - proxy) / 2, (rule + proxy) / 2 + .12 * (u - v)
    if family == "direct":
        a, b = d, d * np.tanh(u)
    elif family == "context_modulated":
        a, b = d * np.tanh(u), d * np.tanh(v)
    elif family == HELD_OUT_FAMILY:
        a = d * np.tanh(u * v) * (w > 0)
        b = d * np.tanh(u - v) * (w <= 0)
    else:
        raise ValueError(f"Unknown mechanism family {family!r}")
    return base[:, None] + a[:, None] * np.cos(angles) + b[:, None] * np.sin(angles)


def draw_patch_effects(rng, rotation, family, angles, n):
    # Masks apply to rotated coordinates. The ranking code receives effects,
    # not the rotation, candidate angle, or privileged unrotated coordinates.
    recipient = latent_examples(rng, n)
    donor = latent_examples(rng, n)
    axes = np.argsort(rng.random((n, WIDTH)), axis=1)
    rows = np.arange(n)
    a, b = recipient @ rotation, donor @ rotation
    a[rows, axes[:, 0]] = b[rows, axes[:, 0]]
    two_axes = rng.random(n) < .5
    a[rows[two_axes], axes[two_axes, 1]] = b[rows[two_axes], axes[two_axes, 1]]
    return signatures(a @ rotation.T, family, angles) - signatures(recipient, family, angles)


def active_order(signatures, n, noise=NOISE_SD):
    """Greedy logarithmic pairwise separation using candidate predictions only."""
    i, j = np.triu_indices(signatures.shape[1], k=1)
    gain = (signatures[:, i] - signatures[:, j]) ** 2 / noise ** 2
    info = np.zeros(len(i))
    remaining = np.ones(len(signatures), dtype=bool)
    chosen = []
    for _ in range(n):
        # Log gives diminishing returns to already well-separated pairs.
        objective = (np.log1p(info + gain) - np.log1p(info)).sum(axis=1)
        best = int(np.argmax(np.where(remaining, objective, -np.inf)))
        chosen.append(best)
        remaining[best] = False
        info += gain[best]
    return np.array(chosen)


def rank_losses(predicted, measured, sign_only=False):
    """Blind scorer: rank candidates without family name or answer slots."""
    if sign_only:
        return ((np.sign(predicted) - np.sign(measured[:, None])) ** 2).sum(axis=0)
    return ((predicted - measured[:, None]) ** 2).sum(axis=0)


def reject_all(loss, budget, alpha=.05):
    """Conservative best-fit test under independent, known Gaussian noise."""
    if budget == 0:
        return False
    if budget < 0 or budget % 2:
        raise ValueError("a nonnegative even budget is required")
    # Chi-square survival function for even degrees of freedom.
    x = float(loss.min()) / (2. * NOISE_SD ** 2)
    if x == 0.:
        return False
    logs = [i * math.log(x) - math.lgamma(i + 1) for i in range(budget // 2)]
    peak = max(logs)
    return peak - x + math.log(sum(math.exp(t - peak) for t in logs)) < math.log(alpha)


def reveal_metrics(loss, correct, query, grouping):
    ranks = np.sort(loss)
    best = np.flatnonzero(np.isclose(loss, ranks[0], rtol=0, atol=1e-12))
    hits = float(np.any(best == correct)) / len(best)
    group_hit = float(np.mean(grouping[best] == grouping[correct]))
    query_error = float(np.abs(query[:, best] - query[:, [correct]]).mean())
    return dict(exact=hits, pair=group_hit, query_mae=query_error)


def trial(seed, family):
    rng, cal_rng, query_rng, noise_rng = [np.random.default_rng(s)
                                         for s in seed.spawn(4)]
    rotation = np.linalg.qr(rng.normal(size=(WIDTH, WIDTH)))[0]
    slot_order = rng.permutation(SLOTS)
    # Per-target phase offsets and anonymous slot permutations prevent using
    # one candidate's fixed label, position or coefficient as evidence.
    angles = (PAIR_ANGLES + rng.uniform(-np.pi, np.pi))[slot_order]
    groups = slot_order // 2
    correct = int(rng.integers(SLOTS))
    obs = signatures(latent_examples(rng, QUERY_SIZE), family, angles)
    max_obs_gap = float(np.ptp(obs, axis=1).max())
    if max_obs_gap != 0.:
        raise AssertionError("Candidate scores diverged on ordinary observations")
    # Keep absent-target columns private; they never inform selection.
    anchor = angles[correct] - .08 * (slot_order[correct] % 2)
    latent_angles = np.r_[angles, anchor + .17, anchor + .68]
    pool = draw_patch_effects(cal_rng, rotation, family, latent_angles, POOL_SIZE)
    candidates = pool[:, :SLOTS]
    active = active_order(candidates, max(BUDGETS))
    random = cal_rng.permutation(POOL_SIZE)[:max(BUDGETS)]
    # Same oracle and independent fixed noise draw. Neither selection policy
    # sees the ground truth or measurements up front.
    noise = noise_rng.normal(0, NOISE_SD, POOL_SIZE)
    measured = candidates[:, correct] + noise
    ranks = {}
    for name, order, signs in (("random_rmse", random, False),
                               ("active_rmse", active, False),
                               ("active_sign", active, True)):
        ranks[name] = {k: rank_losses(candidates[order[:k]], measured[order[:k]], signs)
                       for k in BUDGETS}
    # All rankings frozen before independent query generation and reveal.
    query = draw_patch_effects(query_rng, rotation, family, angles, QUERY_SIZE)
    outcomes = {method: {k: reveal_metrics(loss, correct, query, groups)
                         for k, loss in budget.items()} for method, budget in ranks.items()}
    for k in BUDGETS:
        preds = candidates[active[:k]]
        outcomes["active_rmse"][k]["false_reject_present"] = float(
            reject_all(ranks["active_rmse"][k], k))
        for j, label in enumerate(("reject_near_absent", "reject_far_absent")):
            observed = (pool[:, SLOTS + j] + noise)[active[:k]]
            outcomes["active_rmse"][k][label] = float(reject_all(rank_losses(preds, observed), k))
    return outcomes


def interval(draws):
    return list(map(float, np.quantile(draws, [.025, .975])))


def summarize(trials, rng):
    report = {}
    indices = rng.integers(len(trials), size=(4000, len(trials)))
    for k in BUDGETS:
        row = {}
        for m in METHODS:
            row[m] = {}
            for metric in trials[0][m][k]:
                a = np.array([trial[m][k][metric] for trial in trials])
                row[m][metric] = {"mean": float(a.mean()), "95pct": interval(a[indices].mean(1))}
        delta = np.array([t["active_rmse"][k]["exact"] - t["random_rmse"][k]["exact"]
                          for t in trials])
        row["active_minus_random_exact"] = {"mean": float(delta.mean()),
                                             "95pct": interval(delta[indices].mean(1))}
        report[k] = row
    return report


def run(root, replicates):
    if replicates < 8:
        raise ValueError("at least eight independent targets per family required")
    families = np.random.SeedSequence(root).spawn(len(FAMILIES))
    rows = {}
    for family, seed in zip(FAMILIES, families):
        seeds = seed.spawn(replicates + 1)
        trials = [trial(s, family) for s in seeds[:-1]]
        rows[family] = summarize(trials, np.random.default_rng(seeds[-1]))
    return {
        "protocol": "blind-twin-discrimination-v1",
        "root_seed": root,
        "targets_per_family": replicates,
        "held_out_family": HELD_OUT_FAMILY,
        "candidate_count": SLOTS,
        "candidate_pair_count": SLOTS // 2,
        "max_exact_observational_logit_gap": 0.,
        "patch_pool_size": POOL_SIZE,
        "independent_query_size": QUERY_SIZE,
        "oracle_gaussian_measurement_noise_sd": NOISE_SD,
        "active_open_set_rejection_alpha": .05,
        "open_set_nearest_candidate_angular_gaps_radians": [.09, .60],
        "uncertainty_unit": "independent synthetic target; percentile bootstrap, paired for contrasts",
        "by_family": rows,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=int, default=24017)
    cli.add_argument("--replicates", type=int, default=300)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = run(args.root, args.replicates)
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["numpy"] = np.__version__
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for family, row in result["by_family"].items():
        for budget in BUDGETS:
            print(f"{family} @ {budget}: " + ", ".join(
                f"{m} exact={row[budget][m]['exact']['mean']:.3f}"
                for m in METHODS))


if __name__ == "__main__":
    main()

