"""Score-blind context-control matching on a disjoint frozen BERT grid."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from frozen_noise_audit import (FrozenBert, MODES, MODEL, REVISION, VOCAB_HASH,
                                WEIGHT_HASH, load_checkpoint, roundtrip)

SUBJECTS = ("song", "poem", "show", "play")
PAIRS = (("happy", "sad"), ("calm", "angry"), ("strong", "fragile"),
         ("honest", "corrupt"), ("friendly", "hostile"), ("easy", "difficult"),
         ("clean", "dirty"), ("smooth", "rough"))
CONTEXTS = ("class", "lesson", "meal", "ride", "dance", "meeting",
            "event", "trip", "offer", "gift", "painting", "match")
CONTROLS = ("identity", "ordinary_context", "nearest_context", "scaled_context", "live")
CONTROL_BAND = (.75, 4/3)


def design_bases(source, live, ordinary, donors):
    """Select and scale using only FP32 activation vectors, never scores."""
    live_norm = float(np.linalg.norm(live - source))
    norms = np.linalg.norm(donors - source, axis=1)
    if live_norm <= 0 or not (norms > 0).any():
        raise ValueError("nonzero live and at least one nonzero context displacement required")
    idx = int(np.argmin(np.where(norms > 0, np.abs(np.log(np.maximum(norms, 1e-30) / live_norm)), np.inf)))
    closest = donors[idx]
    scaled = source + (closest - source) * np.float32(live_norm / norms[idx])
    return (source, ordinary, closest, scaled, live), idx


def evaluate_slot(model, subject, words):
    positive, negative = words

    def captures(noun, word):
        t = ("[CLS]", "the", noun, "was", word, ".", "it", "was", "[MASK]", ".", "[SEP]")
        return model.capture(t)

    recipient = captures(subject, positive)
    live = captures(subject, negative)[4]
    ordinary_subject = SUBJECTS[(SUBJECTS.index(subject) + 1) % len(SUBJECTS)]
    ordinary = captures(ordinary_subject, positive)[4]
    donors = np.stack([captures(noun, positive)[4] for noun in CONTEXTS])
    vectors, idx = design_bases(recipient[4], live, ordinary, donors)
    displacements = np.stack(vectors) - recipient[4]
    distances = np.linalg.norm(displacements, axis=1)
    cosine = (displacements @ displacements[-1]) / np.maximum(distances * distances[-1], 1e-30)
    rows = []
    for mode in MODES:
        stored = roundtrip(recipient, mode)
        base = model.readout(stored, 8, words)
        vector_effects = []
        for v in vectors:
            patched = stored.copy()
            patched[4] = roundtrip(v, mode)
            vector_effects.append(model.readout(patched, 8, words) - base)
        rows.append(vector_effects)
    return np.asarray(rows), distances, cosine, CONTEXTS[idx]


def crossed_boot(grid, seed=8741):
    """Resample subject rows and adjective-pair columns, retaining pairing."""
    n, m = grid.shape[:2]
    rng = np.random.default_rng(seed)
    i = rng.integers(n, size=(4000, n))
    j = rng.integers(m, size=(4000, m))
    return grid[i[:, :, None], j[:, None, :]]


def rms(x, axis):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def summarize_ratio(values, tested):
    measured = rms(values, (0, 1))
    boot = rms(tested, (1, 2))
    if measured[-1] == 0 or np.any(boot[:, -1] == 0):
        return {name: None for name in CONTROLS[:-1]}
    r = measured[:-1] / measured[-1]
    samples = boot[:, :-1] / boot[:, -1, None]
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return {name: {"ratio": float(r[i]), "95pct": [float(lo[i]), float(hi[i])],
                   "within_screen": bool(CONTROL_BAND[0] <= lo[i] <= hi[i] <= CONTROL_BAND[1])}
            for i, name in enumerate(CONTROLS[:-1])}


def run(model):
    rows = [evaluate_slot(model, s, a) for s in SUBJECTS for a in PAIRS]
    effects, norms, cosines, donor = zip(*rows)
    grid_shape = (len(SUBJECTS), len(PAIRS))
    effects = np.asarray(effects).reshape(*grid_shape, len(MODES), len(CONTROLS))
    norms, cosines = np.asarray(norms), np.asarray(cosines)
    deviations = effects[:, :, 1:] - effects[:, :, :1]
    summary = {}
    for i, mode in enumerate(MODES[1:]):
        x = deviations[:, :, i]
        summary[mode] = {"storage_error_rms": dict(zip(CONTROLS, rms(x, (0, 1)).tolist())),
                         "control_to_live_error_rms": summarize_ratio(x, crossed_boot(x))}
    return {"protocol": "frozen-bert-matched-storage-v1", "model": MODEL, "revision": REVISION,
            "weights_sha256": WEIGHT_HASH, "vocab_sha256": VOCAB_HASH, "numpy": np.__version__,
            "runtime": "NumPy/SciPy CPU, FP32 inference; lossy storage roundtrips only",
            "subjects": SUBJECTS, "adjective_pairs": PAIRS, "donor_pool": CONTEXTS,
            "identifying_slots": len(rows), "controls": CONTROLS, "settings": MODES,
            "predeclared_control_to_live_screen_band": CONTROL_BAND,
            "median_control_displacement_relative_to_live": dict(zip(
                CONTROLS, np.median(norms / norms[:, -1, None], 0).tolist())),
            "median_displacement_cosine_to_live": dict(zip(CONTROLS, np.median(cosines, 0).tolist())),
            "fp32_effect_rms": dict(zip(CONTROLS, rms(effects[:, :, 0], (0, 1)).tolist())),
            "by_storage": summary, "effects": effects.tolist(), "norms": norms.tolist(),
            "cosines": cosines.tolist(), "selected_donor_by_slot": donor}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--vocab", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = run(FrozenBert(*load_checkpoint(args.weights, args.vocab)))
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in (
        "by_storage", "median_control_displacement_relative_to_live",
        "median_displacement_cosine_to_live", "fp32_effect_rms")}, indent=2))


if __name__ == "__main__":
    main()
