"""Audit rank-four key/value edits on held-out operand identities."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from key_value_audit import ROOT_SEEDS, query_pairs, slots
from phase_shift import DELTAS, harmonics, match, measure
from transformer_transfer import D, TEST_MODULI, train_target


def fourier_curve(table, fit, select, p):
    """Select a frequency pair by joint validation error; refit neither on validation nor test."""
    design = {k: harmonics(np.arange(p), k, p) for k in range(1, (p+1)//2)}
    best = None
    for i, j in itertools.combinations(design, 2):
        x = np.column_stack((design[i], design[j]))
        x -= x[fit].mean(axis=0)
        w = np.linalg.lstsq(x[fit], table[fit], rcond=None)[0]
        pred = x @ w
        error = float(np.square(pred[select]-table[select]).mean())
        if best is None or error < best[0]:
            best = (error, (i, j), pred)
    return best


@torch.no_grad()
def audit_position(model, p, logits, sums, evidence, seed_rng, pos):
    residual, q, k, v = evidence
    # Copy the state to recover the exact v0.7 partition without advancing the main RNG.
    clone = np.random.default_rng()
    clone.bit_generator.state = seed_rng.bit_generator.state
    fit, select, held = np.split(clone.permutation(p), [p//2, 7*p//10])
    (origin, donor, step), expected_held = query_pairs(p, seed_rng, pos)
    assert held.tolist() == expected_held
    old, new = (origin//p, donor//p) if pos == 0 else (origin%p, donor%p)
    assert np.isin(old, held).all() and np.isin(new, held).all()
    ix = np.arange(p) * (p if pos == 0 else 1)
    table = np.concatenate([x[ix, pos].reshape(p, D).numpy() for x in (k, v)], axis=1).astype(np.float64)
    center = table[fit].mean(axis=0)
    scale = np.repeat(np.sqrt(np.square((table[fit]-center).reshape(-1, 2, D)).mean(axis=(0, 2))), D)
    assert (scale > 0).all()
    z = (table-center)/scale
    loss, freqs, f = fourier_curve(z, fit, select, p)
    _, _, vt = np.linalg.svd(z[fit], full_matrices=False)
    basis = vt[:4].T
    grid = np.arange(p)
    score = z[fit] @ basis
    interp = np.stack([np.interp(grid, fit, c, period=p) for c in score.T], axis=1) @ basis.T
    delta = lambda table: (table[new]-table[old])*scale
    fd, pd = delta(f), delta(interp)
    oracle = delta((z @ basis) @ basis.T)
    reverse = (f[(old-step)%p]-f[old])*scale
    zeros = np.zeros_like(fd)
    k0, v0 = k[origin], v[origin]

    def replay(edit=None, key=True, value=True, full=False):
        kk, vv = k0.clone(), v0.clone()
        if full:
            kk[:, pos], vv[:, pos] = k[donor, pos], v[donor, pos]
        elif edit is not None:
            ek, ev = np.split(edit, 2, axis=1)
            if key:
                kk[:, pos] += torch.as_tensor(ek, dtype=kk.dtype).reshape(-1, 2, D//2)
            if value:
                vv[:, pos] += torch.as_tensor(ev, dtype=vv.dtype).reshape(-1, 2, D//2)
        w = torch.softmax(torch.einsum("nhd,nshd->nsh", q[origin], kk)/(D//2)**0.5, dim=1)
        c = torch.einsum("nsh,nshd->nhd", w, vv)
        h = residual[origin] + model.attention.out_proj(c.reshape(-1, D))
        return model.decode(h).numpy()

    norm_errors = []
    def equalize(a, b):
        pair = [match(x, y) for x, y in zip(np.split(a, 2, axis=1), np.split(b, 2, axis=1))]
        norm_errors.extend(float(np.abs(np.linalg.norm(x, axis=1)-np.linalg.norm(y, axis=1)).max())
                           for x, y in pair)
        return tuple(np.concatenate(x, axis=1) for x in zip(*pair))
    pf, pp = equalize(fd, pd)
    of, op = equalize(fd, oracle)
    sf, sr = equalize(fd, reverse)
    base, full = replay(zeros), replay(full=True)
    errs = [float(np.abs(logits[origin]-base).max()), float(np.abs(logits[donor]-full).max())]
    assert np.allclose(logits[origin], base, atol=.002, rtol=.0003)
    assert np.allclose(logits[donor], full, atol=.002, rtol=.0003)
    assert max(norm_errors) < 1e-10
    outputs = {"unchanged":base, "whole_token":logits[donor], "full_kv":full,
               "fourier":replay(fd), "interpolated_pca":replay(pd), "oracle_pca":replay(oracle),
               "predictive_match_fourier":replay(pf), "predictive_match_pca":replay(pp),
               "predictive_match_fourier_k_only":replay(pf, value=False),
               "predictive_match_fourier_v_only":replay(pf, key=False),
               "oracle_match_fourier":replay(of), "oracle_match_pca":replay(op),
               "direction_match_forward":replay(sf), "direction_match_reverse":replay(sr)}
    initial, target = sums[origin], sums[donor]
    opposite = (initial-step)%p
    def summarize(take):
        return {n:measure(y[take], target[take], opposite[take], initial[take], p)
                for n,y in outputs.items()}
    return {"queries":len(origin), "frequencies":freqs, "fit":fit.tolist(), "select":select.tolist(),
            "held":held.tolist(), "validation_mse_fourier":loss,
            "validation_mse_interpolated_pca":float(np.square(interp[select]-z[select]).mean()),
            "metrics":summarize(slice(None)), "max_norm_error":max(norm_errors), "replay_errors":errs,
            "by_shift":{str(d):summarize(step==d) for d in DELTAS if (step==d).any()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=ROOT_SEEDS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    targets = []
    for j,p in enumerate(TEST_MODULI):
        for i in range(3):
            seed = args.seed + 30000 + 100*j + i
            print("Target", p, seed, flush=True)
            model, _, sums, logits, steps = train_target(p, seed)
            _, *evidence = slots(model, p)
            rng = np.random.default_rng(600000+seed)
            pos = {str(s):audit_position(model,p,logits,sums,evidence,rng,s) for s in (0,1)}
            targets.append({"target_seed":seed,"modulus":p,"training_steps":steps,"positions":pos,
                            "full_table_accuracy":float(np.mean(logits.argmax(axis=1)==sums))})
    files = ("joint_fourier.py","key_value_audit.py","phase_shift.py","transformer_transfer.py",
             "calibration_sweep.py","blinded.py")
    result = {"protocol":"joint-fourier-v0.8","root_seed":args.seed,"targets":targets,
              "runtime":{"device":"cpu","colab_runtime":"COLAB_RELEASE_TAG" in os.environ,
                         "numpy":np.__version__,"torch":str(torch.__version__),
                         "source_hashes":{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                          for f in files}}}
    args.output.write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n")


if __name__ == "__main__":
    main()
