"""Compare shared and separate key/value doses on held operand identities."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize, softmax

from activation_budget import distance, ridge
from error_calibration import queries
from fixed_scale import fit_scales
from input_features import maps
from key_value_audit import slots
from objectives_factorial import split
from periodic_kernel import OFFSETS
from rank_evidence import table_at
from transformer_transfer import D, TEST_MODULI, train_target

MENU = (0., .0625, .125, .25, .5, 1.)
ROOTS = (14731, 19301)
SHARED = [(d, d) for d in MENU]
SEPARATE = sorted(((k, v) for k in MENU for v in MENU), key=lambda d: (sum(d), max(d), d))


def choose(doses, errors):
    """Prefer lower total intervention effort on ties."""
    return min(doses, key=lambda d: (int(errors[d].sum()), sum(d), max(d), d))


@torch.no_grad()
def site(model, p, seed, pos, sums, logits, acts, fit, val, held):
    res, q, k, v = acts
    table = table_at(k, v, p, pos)
    scales = fit_scales(table, fit[:6], p)
    fitted = ridge(maps(p, seed)["circular_anchors"], table, fit)
    slot = (torch.arange(3) == pos)[None, :, None, None]

    def collect(ids):
        o, d, old, new, shift = queries(ids, OFFSETS, p, pos)
        target = sums[d]
        mag = torch.as_tensor(np.array([scales[int(s)][0] for s in shift]), dtype=k.dtype)
        shape = (-1, 2, D)
        learned = normalize(torch.as_tensor(fitted[new] - fitted[old], dtype=k.dtype).reshape(shape),
                            dim=2) * mag[:, :, None]
        donor = torch.as_tensor(table[new] - table[old], dtype=k.dtype).reshape(shape)
        donor_direction = normalize(donor, dim=2) * mag[:, :, None]

        def replay(delta):
            kk = k[o] + slot * delta[:, 0].reshape(-1, 1, 2, D // 2)
            vv = v[o] + slot * delta[:, 1].reshape(-1, 1, 2, D // 2)
            w = softmax(torch.einsum("nhd,nshd->nsh", q[o], kk) / (D // 2)**.5, dim=1)
            c = torch.einsum("nsh,nshd->nhd", w, vv).reshape(-1, D)
            return model.decode(res[o] + model.attention.out_proj(c)).numpy()

        baseline = replay(torch.zeros_like(learned))
        full = replay(donor)
        assert np.allclose(baseline, logits[o], atol=.002, rtol=.0003)
        assert np.allclose(full, logits[d], atol=.002, rtol=.0003)
        controls = {"no_edit": distance(baseline, target, p),
                    "full_donor": distance(full, target, p)}
        grids = {}
        for name, directions in (("ridge", learned), ("donor_direction", donor_direction)):
            grids[name] = {pair: distance(replay(directions * torch.tensor(pair)[None, :, None]), target, p)
                           for pair in SEPARATE}
            assert np.array_equal(grids[name][(0., 0.)], controls["no_edit"])
        return controls, grids

    _, tuning = collect(val)
    controls, test = collect(held)
    base = controls["no_edit"]

    def summary(values):
        return dict(count=len(values), total=int(values.sum()), exact=int((values == 0).sum()),
                    improved=int((values < base).sum()), harmed=int((values > base).sum()))

    out = {"controls": {name: summary(e) for name, e in controls.items()}, "methods": {}}
    for name, grid in test.items():
        rec = {}
        alternatives = {"shared": SHARED, "separate": SEPARATE,
                        "value_only": [d for d in SEPARATE if d[0] == 0],
                        "key_only": [d for d in SEPARATE if d[1] == 0]}
        for label, menu in alternatives.items():
            dose = choose(menu, tuning[name])
            rec[label] = {"dose": dose, **summary(grid[dose])}
        # Held labels pick the dose here: descriptive oracle, never a policy.
        rec["held_site_oracle"] = summary(grid[choose(SEPARATE, grid)])
        rec["held_query_oracle"] = summary(np.minimum.reduce(list(grid.values())))
        rec["grid"] = [{"dose": pair, "validation_error_total": int(tuning[name][pair].sum()),
                        **summary(err)} for pair, err in grid.items()]
        out["methods"][name] = rec
    return out


def run(root, count):
    torch.set_num_threads(1)
    results = []
    for j, p in enumerate(TEST_MODULI):
        for i in range(count):
            seed = root + 312000 + 100*j + i
            model, _, sums, logits, steps = train_target(p, seed)
            model.requires_grad_(False)
            _, *acts = slots(model, p)
            fit, val, held = split(p, seed)
            assert not (set(fit) & set(val) or set(fit) & set(held) or set(val) & set(held))
            print(p, seed, steps, flush=True)
            results.append({"seed": seed, "modulus": p, "grid_accuracy": float((logits.argmax(1) == sums).mean()),
                            "steps": steps, "fit": fit.tolist(), "validation": val.tolist(),
                            "held": held.tolist(), "sites": {str(pos): site(model, p, seed, pos, sums,
                            logits, acts, fit, val, held) for pos in (0, 1)}})
    return {"protocol": "mechanism-twins-block-dose-v1", "root": root, "targets": results,
            "runtime": {"colab": "COLAB_RELEASE_TAG" in os.environ, "torch": str(torch.__version__),
                        "numpy": np.__version__}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=int, choices=ROOTS, required=True)
    parser.add_argument("--models-per-modulus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    a.output.write_text(json.dumps(run(a.root, a.models_per_modulus), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
