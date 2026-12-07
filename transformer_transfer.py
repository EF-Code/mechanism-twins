"""Intervention forecasts on learned modular-addition attention models."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from blinded import metrics, ridge
from calibration_sweep import BUDGETS, METHODS, to_tensor, train_predictors

D = 32
TRAIN_MODULUS = 17
TEST_MODULI = (23, 31)
N_PATCHES = 192


def fourier_control(p):
    """Two position-masked heads, exact product circuit, cosine decoder."""
    values = np.arange(p)
    pairs = np.array(list(itertools.product(values, repeat=2)))
    theta = 2 * np.pi * values / p
    tokens = np.column_stack((np.cos(theta), np.sin(theta)))
    # Head 0 attends only to operand a; head 1 attends only to operand b.
    masks = np.array([[True, False], [False, True]])
    attention = np.where(masks, 0.0, -np.inf)
    weights = np.exp(attention) / np.exp(attention).sum(axis=-1, keepdims=True)
    h = np.einsum("ht,ntd->nhd", weights, tokens[pairs]).reshape(-1, 4)
    a, b, c, d = h.T

    def product(x, y):
        return ((x + y) ** 2 - (x - y) ** 2) / 4

    # Four products can be implemented with 8 square-activation units.
    u = np.column_stack((product(a, c) - product(b, d), product(a, d) + product(b, c)))
    intact = u @ tokens.T
    donor = (np.arange(len(h)) + 1) % len(h)
    patched = u[donor] @ tokens.T
    erased = np.zeros_like(u) @ tokens.T
    sums = pairs.sum(axis=1) % p
    expected = np.cos(2 * np.pi * (sums[:, None] - values) / p)
    return {"modulus": p, "input_pairs": len(pairs),
            "correct_predictions": int((intact.argmax(axis=1) == sums).sum()),
            "joint_circuit_patch_matches_donor": int((patched.argmax(axis=1) == sums[donor]).sum()),
            "erase_max_absolute_logit": float(np.abs(erased).max()),
            "cosine_identity_max_error": float(np.abs(intact - expected).max())}


class TinyTransformer(nn.Module):
    """One causal readout token, learned two-head attention, residual MLP."""
    def __init__(self, p):
        super().__init__()
        self.token = nn.Embedding(p + 1, D)
        self.position = nn.Parameter(torch.randn(3, D) * 0.1)
        self.attention = nn.MultiheadAttention(D, 2, batch_first=True)
        self.ln1 = nn.LayerNorm(D)
        self.ln2 = nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, D))
        self.readout = nn.Linear(D, p)
        self.p = p

    def encode(self, pairs):
        end = torch.full_like(pairs[:, :1], self.p)
        x = self.token(torch.cat((pairs, end), dim=1)) + self.position
        z = self.ln1(x)
        # The readout is last; it attends only to present/earlier positions.
        summary, _ = self.attention(z[:, 2:3], z, z, need_weights=False)
        return x[:, 2] + summary[:, 0]

    def decode(self, residual):
        return self.readout(residual + self.ff(self.ln2(residual)))

    def forward(self, pairs):
        return self.decode(self.encode(pairs))


def aligned_logit_fraction(logits, sums):
    """Output statistic only; does not establish an internal circuit."""
    n, p = logits.shape
    centered = logits - logits.mean(axis=1, keepdims=True)
    aligned = centered[np.arange(n)[:, None], (sums[:, None] + np.arange(p)) % p]
    profile = aligned.mean(axis=0)
    return float(n * np.square(profile).sum() / max(np.square(aligned).sum(), 1e-10))


def train_target(p, seed):
    torch.manual_seed(seed)
    pairs = np.array(list(itertools.product(range(p), repeat=2)), dtype=np.int64)
    X = torch.from_numpy(pairs)
    labels = pairs.sum(axis=1) % p
    y = torch.from_numpy(labels)
    model = TinyTransformer(p)
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    for step in range(1, 651):
        ids = rng.choice(len(pairs), min(256, len(pairs)), replace=False)
        opt.zero_grad()
        nn.functional.cross_entropy(model(X[ids]), y[ids]).backward()
        opt.step()
        if step >= 300 and step % 50 == 0:
            with torch.no_grad():
                exact = (model(X).argmax(dim=1) == y).float().mean()
            if float(exact) == 1:
                break
    model.eval()
    with torch.no_grad():
        hidden = model.encode(X).numpy()
        all_logits = model.decode(to_tensor(hidden)).numpy()
    return model, hidden, labels, all_logits, step


def make_case(p, seed):
    model, hidden, sums, all_logits, steps = train_target(p, seed)
    rng = np.random.default_rng(seed + 100000)
    q = np.linalg.qr(rng.normal(size=(D, D)))[0].astype(np.float32)
    exposed = hidden @ q
    contrast = p // 2

    @torch.no_grad()
    def score(z):
        logits = model.decode(to_tensor(z @ q.T)).numpy().astype(np.float64)
        return logits[:, 0] - logits[:, contrast]

    def patch(pool, n):
        a, b = rng.choice(pool, (2, n))
        while np.any(a == b):
            same = a == b
            b[same] = rng.choice(pool, sum(same))
        recipient, donor = exposed[a], exposed[b]
        width = rng.choice((4, 8, 16), n)
        axes = np.argsort(rng.random((n, D)), axis=1)
        mask = np.argsort(axes, axis=1) < width[:, None]
        edited = np.where(mask, donor, recipient)
        base, endpoint = score(recipient), score(donor)
        return recipient, edited - recipient, base, endpoint, width, score(edited) - base

    ids = rng.permutation(len(exposed))
    obs_idx, cal_idx, test_idx = np.split(ids, (len(ids)//3, 2*len(ids)//3))
    z = exposed[obs_idx]
    v = score(z)
    zc = z - z.mean(0)
    prior = ridge(zc, v - v.mean(), penalty=0.25)
    _, sd, _, _, _, sy = patch(cal_idx, max(BUDGETS))
    a, delta, recipient, donor, width, effect = patch(test_idx, N_PATCHES)
    obs = delta @ prior
    entries = {}
    for k in BUDGETS:
        s = sd[:k]
        update = ridge(s, sy[:k] - s @ prior, penalty=0.5)
        grad = prior + update
        linear = delta @ grad
        x = np.column_stack((
            recipient, donor, donor - recipient, obs, linear,
            np.linalg.norm(delta, axis=1), np.sum(a * delta, axis=1),
            np.linalg.norm(a, axis=1), width,
            np.full(len(delta), np.linalg.norm(grad)),
            np.sum(np.abs(delta), axis=1), np.full(len(delta), np.log2(k + 1)),
        ))
        entries[k] = x, linear
    return {"modulus": p, "seed": seed, "effect": effect, "obs_pred": obs,
            "entries": entries, "steps": steps, "input_pairs": len(sums),
            "readout_contrast": [0, contrast],
            "full_grid_accuracy": float((all_logits.argmax(axis=1) == sums).mean()),
            "aligned_logit_fraction": aligned_logit_fraction(all_logits, sums),
            "split_pair_counts": [len(obs_idx), len(cal_idx), len(test_idx)]}


def run(seed):
    train = [make_case(TRAIN_MODULUS, seed + 10000 + i) for i in range(6)]
    val = [make_case(TRAIN_MODULUS, seed + 20000 + i) for i in range(3)]
    test = [make_case(p, seed + 30000 + 100*j + i) for j,p in enumerate(TEST_MODULI) for i in range(3)]
    predict, penalty, epoch = train_predictors(train, val, seed)
    forecasts = {c["seed"]: {k: predict(c, k) for k in BUDGETS} for c in test}

    def summarize(group):
        y = np.concatenate([c["effect"] for c in group])
        return {str(k): {m: metrics(y, np.concatenate([forecasts[c["seed"]][k][m] for c in group]))
                         for m in METHODS} for k in BUDGETS}

    def properties(c):
        return {k: v for k, v in c.items() if k not in ("effect","obs_pred","entries")}

    return {
        "protocol": "attention-modular-addition-v0.4", "root_seed": seed,
        "train_modulus": TRAIN_MODULUS, "test_moduli": TEST_MODULI, "budgets": BUDGETS,
        "selection": {"epoch": epoch, "linear_penalty": penalty},
        "fourier_controls": [fourier_control(p) for p in (TRAIN_MODULUS, *TEST_MODULI)],
        "training_targets": [properties(c) for c in train], "validation_targets": [properties(c) for c in val],
        "pooled_test": summarize(test),
        "by_modulus": {str(p): summarize([c for c in test if c["modulus"] == p]) for p in TEST_MODULI},
        "test_targets": [{**properties(c), "metrics": summarize([c])} for c in test],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = run(args.seed)
    source = Path(__file__)
    data["runtime"] = {
        "device": "cpu", "colab_runtime": "COLAB_RELEASE_TAG" in os.environ,
        "numpy": np.__version__, "torch": str(torch.__version__),
        "hashes": {f: hashlib.sha256(source.with_name(f).read_bytes()).hexdigest()
                   for f in ("transformer_transfer.py", "calibration_sweep.py", "blinded.py")},
    }
    args.output.write_text(json.dumps(data, separators=(",",":"), allow_nan=False) + "\n")
    print("test accuracy", [x["full_grid_accuracy"] for x in data["test_targets"]])
    for k, row in data["pooled_test"].items():
        print(k, {m: round(row[m]["mae"], 5) for m in ("calibrated_ridge","shared_linear","shared_neural")})


if __name__ == "__main__":
    main()
