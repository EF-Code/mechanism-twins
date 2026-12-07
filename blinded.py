"""Predict activation-patch effects on unseen synthetic networks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Each pair is held out jointly: unseen Boolean task and target activation.
SPLITS = {
    "train": (("xor", "tanh"), ("majority", "silu"), ("and_or", "tanh")),
    "validation": (("exact_one", "silu"),),
    "test": (("mux", "relu"), ("parity4", "gelu")),
}
ACT = {"tanh": nn.Tanh, "silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU}
WIDTH = 6
SUPPORT = 32
THRESHOLD = 0.1


def truth(bits: np.ndarray, task: str) -> np.ndarray:
    a, b, c, d = bits.T.astype(bool)
    if task == "xor":
        return a ^ b
    if task == "majority":
        return bits[:, :3].sum(axis=1) >= 2
    if task == "and_or":
        return (a & b) | c
    if task == "exact_one":
        return bits[:, :3].sum(axis=1) == 1
    if task == "mux":
        return np.where(a, b, c)
    if task == "parity4":
        return a ^ b ^ c ^ d
    raise ValueError(task)


def sample(rng, task, n, curriculum=None):
    bits = rng.integers(0, 2, (n, 4))
    y = 2.0 * truth(bits, task) - 1.0
    proxy = y.copy()
    if curriculum is not None:
        # One route is sometimes blinded, depending on the curriculum.
        # The network itself receives no route mask or feature restrictions.
        mask_rule, mask_proxy = ((0.05, 0.55), (0.55, 0.05), (0.35, 0.35))[curriculum]
        rule = y * (rng.random(n) >= mask_rule)
        proxy = proxy * (rng.random(n) >= mask_proxy)
    else:
        rule = y
    nuisance = rng.normal(0, 0.8, (n, WIDTH - 2))
    return np.column_stack((rule, proxy, nuisance)).astype(np.float32), y


def patch_pairs(recipient, donor, rng):
    n = len(recipient)
    # Draw one or two axes in the exposed (rotated) activation space.
    coords = np.argsort(rng.random((n, WIDTH)), axis=1)
    mask = np.zeros((n, WIDTH), dtype=bool)
    ii = np.arange(n)
    mask[ii, coords[:, 0]] = True
    include_second = rng.random(n) < 0.5
    jj = ii[include_second]
    mask[jj, coords[jj, 1]] = True
    return np.where(mask, donor, recipient), mask


def ridge(x, y, penalty=0.1):
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def make_case(task, activation, seed, curriculum, device):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rotation = np.linalg.qr(rng.normal(size=(WIDTH, WIDTH)))[0].astype(np.float32)
    raw, y = sample(rng, task, 768, curriculum)
    to_tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    target = nn.Sequential(nn.Linear(WIDTH, 24), ACT[activation](), nn.Linear(24, 1)).to(device)
    opt = torch.optim.AdamW(target.parameters(), lr=0.015)
    train_x, train_y = to_tensor(raw @ rotation), to_tensor((y + 1) / 2)
    for _ in range(55):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(target(train_x).flatten(), train_y)
        loss.backward()
        opt.step()
    target.eval()

    @torch.no_grad()
    def score(x):
        return target(to_tensor(x)).flatten().cpu().numpy().astype(np.float64)

    hold_raw, hold_y = sample(rng, task, 256)
    accuracy = float(np.mean((score(hold_raw @ rotation) >= 0) == (hold_y > 0)))
    observed = sample(rng, task, 128)[0] @ rotation
    observed_score = score(observed)
    # Fit gradients from ordinary observations only; centering removes intercept.
    xc = observed - observed.mean(axis=0)
    obs_grad = ridge(xc, observed_score - observed_score.mean())
    obs_rank = int(np.linalg.matrix_rank(xc.astype(np.float64), tol=1e-4))

    def pairs(n):
        # Support and query calls independently generate all endpoints.
        a = sample(rng, task, n)[0] @ rotation
        b = sample(rng, task, n)[0] @ rotation
        changed, mask = patch_pairs(a, b, rng)
        base, donor = score(a), score(b)
        return a, changed - a, base, donor, mask, score(changed) - base

    _, support_d, _, _, _, support_y = pairs(SUPPORT)
    support_grad = ridge(support_d, support_y - support_d @ obs_grad, penalty=0.25) + obs_grad
    a, d, base, donor, mask, delta = pairs(128)
    obs = d @ obs_grad
    calibrated = d @ support_grad
    features = np.column_stack((
        base, donor, obs, calibrated, np.linalg.norm(d, axis=1),
        np.sum(a * d, axis=1), np.linalg.norm(a, axis=1), mask.sum(axis=1),
        np.full(len(d), np.linalg.norm(support_grad)), np.sum(np.abs(d), axis=1),
    ))
    return {"task": task, "activation": activation, "seed": seed,
            "curriculum": curriculum, "target_accuracy": accuracy,
            "observational_rank": obs_rank, "features": features, "delta": delta,
            "mask_size": mask.sum(axis=1), "observational_ridge": obs,
            "patch_calibrated_ridge": calibrated}


def arrays(cases):
    x = np.concatenate([c["features"] for c in cases])
    y = np.concatenate([c["delta"] - c["patch_calibrated_ridge"] for c in cases])
    return x, y


def fit_interpreter(cases, validation, seed, device):
    torch.manual_seed(seed)
    x, y = arrays(cases)
    vx, vy = arrays(validation)
    mean, std = x.mean(0), x.std(0).clip(1e-6)
    as_tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    x, y, vx, vy = as_tensor((x - mean) / std), as_tensor(y), as_tensor((vx - mean) / std), as_tensor(vy)
    model = nn.Sequential(nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Linear(48, 24),
                          nn.SiLU(), nn.Linear(24, 1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = (math.inf, None, 0)
    for epoch in range(1, 81):
        for ids in torch.randperm(len(x), device=device).split(256):
            opt.zero_grad()
            loss = nn.functional.smooth_l1_loss(model(x[ids]).flatten(), y[ids])
            loss.backward()
            opt.step()
        with torch.no_grad():
            mae = float((model(vx).flatten() - vy).abs().mean())
        if mae < best[0]:
            best = mae, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch
    model.load_state_dict(best[1])
    model.eval()

    @torch.no_grad()
    def predict(c):
        return c["patch_calibrated_ridge"] + model(
            as_tensor((c["features"] - mean) / std)).flatten().cpu().numpy()

    return predict, best[2]


def metrics(y, estimate):
    active = np.abs(y) >= THRESHOLD
    return {"mae": float(np.mean(np.abs(y - estimate))),
            "direction_accuracy_active": float(np.mean(np.sign(y[active]) == np.sign(estimate[active])))
            if active.any() else None, "active_queries": int(sum(active)), "queries": len(y)}


def run(root_seed, targets_per_family, device):
    if targets_per_family < 3 or targets_per_family % 3:
        raise ValueError("targets per family must be a positive multiple of 3")
    partitions = {}
    for split_index, (split, groups) in enumerate(SPLITS.items()):
        partitions[split] = [make_case(task, activation,
                                      root_seed + 10000 * (1 + split_index) + 100 * group + i,
                                      i % 3, device)
                             for group, (task, activation) in enumerate(groups)
                             for i in range(targets_per_family)]
    predict, epoch = fit_interpreter(partitions["train"], partitions["validation"], root_seed, device)
    predictions = {}
    for c in partitions["test"]:
        methods = {"no_change": np.zeros_like(c["delta"]),
                   "observational_ridge": c["observational_ridge"],
                   "patch_calibrated_ridge": c["patch_calibrated_ridge"],
                   "learned_residual": predict(c)}
        predictions[c["seed"]] = methods

    def summarize(group):
        delta = np.concatenate([c["delta"] for c in group])
        return {m: metrics(delta, np.concatenate([predictions[c["seed"]][m] for c in group]))
                for m in next(iter(predictions.values()))}

    targets = [{"task": c["task"], "activation": c["activation"], "seed": c["seed"],
                "curriculum": c["curriculum"], "target_accuracy": c["target_accuracy"],
                "observational_rank": c["observational_rank"], "metrics": summarize([c])}
               for c in partitions["test"]]
    gaps = np.array([r["metrics"]["learned_residual"]["mae"] -
                     r["metrics"]["patch_calibrated_ridge"]["mae"] for r in targets])
    rng = np.random.default_rng(root_seed + 123)
    sized = gaps.reshape(-1, targets_per_family)
    # Stratify by fixed task family; this interval is over targets, not families.
    resampled = np.stack([rng.choice(g, size=(2000, len(g)), replace=True) for g in sized])
    total = summarize(partitions["test"])
    return {"protocol": "rotated-targets-v0.2", "root_seed": root_seed,
            "targets_per_family": targets_per_family,
            "splits": {s: [{"task": t, "activation": a} for t, a in v] for s, v in SPLITS.items()},
            "target_counts": {s: len(v) for s, v in partitions.items()},
            "calibration_interventions_per_target": SUPPORT,
            "selected_interpreter_epoch": epoch, "primary_metric": "mae_signed_logit_change",
            "direction_threshold_absolute_delta": THRESHOLD, "pooled_test": total,
            "test_by_family": {t: summarize([c for c in partitions["test"] if c["task"] == t])
                               for t, _ in SPLITS["test"]}, "test_targets": targets,
            "learned_minus_calibrated_mae_95pct_target_bootstrap": np.quantile(
                resampled.mean(axis=(0, 2)), [0.025, 0.975]).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", default=173, type=int)
    p.add_argument("--targets-per-family", default=9, type=int)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--execution-label", default="local")
    args = p.parse_args()
    torch.set_num_threads(1)
    report = run(args.seed, args.targets_per_family, args.device)
    report["runtime"] = {"device": args.device, "execution_label": args.execution_label,
                         "torch": str(torch.__version__), "numpy": np.__version__,
                         "colab_runtime": "COLAB_RELEASE_TAG" in __import__("os").environ,
                         "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["pooled_test"], indent=2))


if __name__ == "__main__":
    main()
