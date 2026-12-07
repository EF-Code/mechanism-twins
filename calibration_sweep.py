"""Cross task/architecture shift with nested target calibration budgets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from blinded import WIDTH, metrics, patch_pairs, ridge, truth

BUDGETS = (0, 4, 8, 16, 32, 64)
TRAIN_TASKS = ("xor", "majority", "and_or")
SEEN_TEST_TASKS = ("xor", "majority")
UNSEEN_TEST_TASKS = ("mux", "parity4")
ARCHITECTURES = {
    # Both share an activation and have the same number of trainable parameters
    # (185); one changes depth rather than merely changing the nonlinearity.
    "shallow": (23,),
    "deep": (9, 11),
}
QUERY_COUNT = 128
OBS_COUNT = 128
METHODS = ("no_change", "observational_ridge", "calibrated_ridge",
           "shared_linear", "shared_neural")


def sample(rng, task, n, curriculum=None):
    # Retain the four noisy original bits. Without these, tasks with
    # equally balanced targets would induce the same feature distribution.
    bits = rng.integers(0, 2, (n, 4))
    y = 2.0 * truth(bits, task) - 1.0
    rule, proxy = y.copy(), y.copy()
    if curriculum is not None:
        a, b = ((0.05, 0.55), (0.55, 0.05), (0.35, 0.35))[curriculum]
        rule *= rng.random(n) >= a
        proxy *= rng.random(n) >= b
    noisy_bits = 2 * bits - 1 + rng.normal(0, 0.35, bits.shape)
    return np.column_stack((rule, proxy, noisy_bits)).astype(np.float32), y


def make_target(arch):
    sizes = (WIDTH, *ARCHITECTURES[arch], 1)
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def to_tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def calibrated_gradient(prior, delta, observed_effects, k):
    x, y = delta[:k], observed_effects[:k]
    return prior + ridge(x, y - x @ prior, penalty=0.25)


def make_case(task, arch, seed, curriculum):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    q = np.linalg.qr(rng.normal(size=(WIDTH, WIDTH)))[0].astype(np.float32)
    x, y = sample(rng, task, 768, curriculum)
    target = make_target(arch)
    opt = torch.optim.AdamW(target.parameters(), lr=0.015)
    x, y = to_tensor(x @ q), to_tensor((y + 1) / 2)
    for _ in range(65):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(target(x).flatten(), y).backward()
        opt.step()
    target.eval()

    @torch.no_grad()
    def score(a):
        return target(to_tensor(a)).flatten().numpy().astype(np.float64)

    raw, labels = sample(rng, task, 256)
    accuracy = np.mean((score(raw @ q) >= 0) == (labels > 0))
    obs = sample(rng, task, OBS_COUNT)[0] @ q
    logit = score(obs)
    centered = obs - obs.mean(axis=0)
    prior = ridge(centered, logit - logit.mean())
    rank = np.linalg.matrix_rank(centered.astype(np.float64), tol=1e-4)

    def patches(n):
        a = sample(rng, task, n)[0] @ q
        b = sample(rng, task, n)[0] @ q
        edited, mask = patch_pairs(a, b, rng)
        recipient = score(a)
        return a, edited - a, recipient, score(b), mask, score(edited) - recipient

    _, sd, _, _, _, sy = patches(max(BUDGETS))
    a, delta, recipient, donor, mask, effect = patches(QUERY_COUNT)
    obs_pred = delta @ prior
    entries = {}
    for k in BUDGETS:
        grad = calibrated_gradient(prior, sd, sy, k)
        linear = delta @ grad
        # The two shared residuals get identical inputs and label budgets.
        feats = np.column_stack((
            recipient, donor, donor - recipient, obs_pred, linear,
            np.linalg.norm(delta, axis=1), np.sum(a * delta, axis=1),
            np.linalg.norm(a, axis=1), mask.sum(axis=1),
            np.full(len(delta), np.linalg.norm(grad)),
            np.sum(np.abs(delta), axis=1), np.full(len(delta), np.log2(k + 1)),
        ))
        entries[k] = (feats, linear)
    return dict(task=task, arch=arch, seed=seed, curriculum=curriculum,
                target_accuracy=float(accuracy), observational_rank=int(rank),
                effect=effect, obs_pred=obs_pred, entries=entries)


def make_split(configs, seed, replicates):
    return [make_case(task, arch, seed + i * 100 + j, j % 3)
            for i, (task, arch) in enumerate(configs) for j in range(replicates)]


def training_arrays(cases):
    x, y = [], []
    for c in cases:
        for k in BUDGETS:
            features, calibrated = c["entries"][k]
            x.append(features)
            y.append(c["effect"] - calibrated)
    return np.vstack(x), np.concatenate(y)


def train_predictors(train, validation, seed):
    torch.manual_seed(seed)
    x, y = training_arrays(train)
    vx, vy = training_arrays(validation)
    mean, sd = x.mean(axis=0), x.std(axis=0).clip(1e-6)
    x, vx = (x - mean) / sd, (vx - mean) / sd
    pad = lambda a: np.column_stack((np.ones(len(a)), a))
    xpad, vpad = pad(x), pad(vx)
    options = [(ridge(xpad, y, p), p) for p in (0.1, 1., 10., 100.)]
    linear, penalty = min(options, key=lambda op: np.mean(np.abs(vpad @ op[0] - vy)))
    x, y, vx, vy = map(to_tensor, (x, y, vx, vy))
    net = nn.Sequential(nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Linear(48, 24),
                        nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = (float("inf"), None, None)
    for epoch in range(1, 61):
        for ids in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            loss = nn.functional.smooth_l1_loss(net(x[ids]).flatten(), y[ids])
            loss.backward()
            opt.step()
        with torch.no_grad():
            mae = float((net(vx).flatten() - vy).abs().mean())
        if mae < best[0]:
            best = (mae, {k: v.detach().clone() for k, v in net.state_dict().items()}, epoch)
    net.load_state_dict(best[1])
    net.eval()

    @torch.no_grad()
    def predict(c, k):
        features, calibrated = c["entries"][k]
        normed = (features - mean) / sd
        return {
            "no_change": np.zeros_like(calibrated),
            "observational_ridge": c["obs_pred"],
            "calibrated_ridge": calibrated,
            "shared_linear": calibrated + pad(normed) @ linear,
            "shared_neural": calibrated + net(to_tensor(normed)).flatten().numpy(),
        }

    return predict, penalty, best[2]


def condition(task, arch):
    return ("task_unseen" if task in UNSEEN_TEST_TASKS else "task_seen") + "__" + (
        "arch_unseen" if arch == "deep" else "arch_seen")


def run(seed, replicates):
    configs = tuple((t, a) for t in (*SEEN_TEST_TASKS, *UNSEEN_TEST_TASKS) for a in ARCHITECTURES)
    train = make_split(tuple((t, "shallow") for t in TRAIN_TASKS), seed + 10000, 6)
    val = make_split(tuple((t, "shallow") for t in TRAIN_TASKS), seed + 20000, 3)
    test = make_split(configs, seed + 30000, replicates)
    predict, penalty, epoch = train_predictors(train, val, seed)
    outcomes = {c["seed"]: {k: predict(c, k) for k in BUDGETS} for c in test}

    def summarize(group):
        truth = np.concatenate([c["effect"] for c in group])
        return {str(k): {m: metrics(truth, np.concatenate(
            [outcomes[c["seed"]][k][m] for c in group])) for m in METHODS} for k in BUDGETS}

    return {
        "protocol": "crossed-calibration-v0.3", "root_seed": seed, "budgets": BUDGETS,
        "training_tasks": TRAIN_TASKS, "seen_test_tasks": SEEN_TEST_TASKS,
        "unseen_test_tasks": UNSEEN_TEST_TASKS,
        "architectures": {a: {"hidden": sizes, "parameters": sum(p.numel() for p in make_target(a).parameters())}
                          for a, sizes in ARCHITECTURES.items()},
        "targets": {"train": len(train), "validation": len(val), "test": len(test)},
        "observations_per_target": OBS_COUNT, "queries_per_target_per_budget": QUERY_COUNT,
        "selected_epoch": epoch, "shared_linear_penalty": penalty,
        "pool": summarize(test),
        "conditions": {name: summarize([c for c in test if condition(c["task"], c["arch"]) == name])
                       for name in sorted({condition(t, a) for t, a in configs})},
        "per_target": [{"seed": c["seed"], "condition": condition(c["task"], c["arch"]),
                        "task": c["task"], "arch": c["arch"], "curriculum": c["curriculum"],
                        "accuracy": c["target_accuracy"], "rank": c["observational_rank"],
                        "mae": {str(k): {m: float(np.abs(c["effect"]-outcomes[c["seed"]][k][m]).mean())
                                        for m in METHODS} for k in BUDGETS}}
                       for c in test],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--replicates", default=6, type=int)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if not 3 <= args.replicates <= 24 or args.replicates % 3:
        p.error("replicates must be a multiple of three between 3 and 24")
    torch.set_num_threads(1)
    result = run(args.seed, args.replicates)
    source = Path(__file__)
    result["runtime"] = {
        "device": "cpu", "torch": str(torch.__version__), "numpy": np.__version__,
        "colab_runtime": "COLAB_RELEASE_TAG" in os.environ,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "blinded_sha256": hashlib.sha256(source.with_name("blinded.py").read_bytes()).hexdigest(),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for k, row in result["pool"].items():
        print(k, {m: round(x["mae"], 4) for m, x in row.items()})


if __name__ == "__main__":
    main()
