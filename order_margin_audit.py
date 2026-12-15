"""Compare two frozen calibration rules for replaying uncertain FP16 orders."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from checkpoint_readout_transfer import METHODS, TINY_CAL_SHA
from fp16_readout_audit import delta
from frozen_noise_audit import FrozenBert, MODEL, REVISION, VOCAB_HASH, WEIGHT_HASH, load_checkpoint, roundtrip
from heldout_readout_audit import PAIRS as OLD_PAIRS, REF, SUBJECTS as OLD_SUBJECTS, tokens

SUBJECTS = ("museum", "garden", "village", "office", "river", "bridge",
            "theater", "market", "hotel", "classroom", "stadium", "library")
PAIRS = (("formal", "informal"), ("deep", "shallow"), ("cheap", "expensive"),
         ("swift", "slow"), ("modern", "ancient"), ("flexible", "rigid"),
         ("thick", "thin"), ("open", "closed"))
TEMPLATES = {
    "original": "[CLS] the {subject} was {word} . it was [MASK] . [SEP]",
    "shifted": "[CLS] the {subject} looked {word} . in fact it seemed [MASK] . [SEP]",
}


def margins(cal_ref, cal_stored):
    error = np.asarray(cal_stored, float) - np.asarray(cal_ref, float)
    if error.ndim != 2 or error.shape[0] < 2 or not np.isfinite(error).all():
        raise ValueError("expected finite calibration errors across at least two subjects")
    endpoint = 2 * float(np.max(np.abs(error)))
    # Spread is the largest absolute discrepancy of any within-column gap.
    # Pool via max across calibration columns, never index by test word.
    gap = float(np.ptp(error, axis=0).max())
    return {"endpoint": endpoint, "gap": gap}


def screen(reference, stored, margin, subset=None):
    reference, stored = np.asarray(reference), np.asarray(stored)
    if reference.ndim != 2 or reference.shape != stored.shape:
        raise ValueError("expected aligned subject-by-pair grids")
    i, j = np.triu_indices(len(reference), 1)
    measurement = stored[i] - stored[j]
    truth = reference[i] - reference[j]
    subset = np.ones(measurement.shape, dtype=bool) if subset is None else subset
    accepted = subset & (np.abs(measurement) > margin)
    wrong = accepted & (np.sign(measurement) != np.sign(truth))
    rows, cols = np.where(subset & ~accepted)
    replay_slots = {(int(x), int(col)) for row, col in zip(rows, cols, strict=True)
                    for x in (i[row], j[row])}
    return dict(total=int(subset.sum()), accepted=int(accepted.sum()),
                wrong=int(wrong.sum()), replay_pairs=int(len(rows)),
                replay_slots=len(replay_slots))


def collect(model, template, *, subjects=SUBJECTS, pairs=PAIRS, dose=1.0):
    if not 0 < dose <= 1:
        raise ValueError("patch dose must be in (0, 1]")
    endpoints = {s: np.empty((len(subjects), len(pairs), 2, 2), dtype=np.float32)
                 for s in ("fp32", "fp16")}
    for u, subject in enumerate(subjects):
        for v, words in enumerate(pairs):
            dst, site, mask = tokens(template, subject, words[0])
            src, source_site, source_mask = tokens(template, subject, words[1])
            if (site, mask) != (source_site, source_mask):
                raise ValueError("unaligned patch")
            recipient, donor = model.capture(dst), model.capture(src)[site]
            patch_site = donor if dose == 1 else recipient[site] + np.float32(dose) * (donor - recipient[site])
            for s, rows in endpoints.items():
                idle = roundtrip(recipient, s)
                active = idle.copy()
                active[site] = roundtrip(patch_site, s)
                rows[u, v] = [model.logits(idle, mask, words), model.logits(active, mask, words)]
    return {k: np.asarray([delta(x, k.split("__")[1])
                           for x in endpoints[k.split("_")[0]].reshape(-1, 2, 2)]
                          ).reshape(len(subjects), len(pairs)).tolist()
            for k in (REF, *METHODS)}


def stress_subset(stored):
    """Select three closest stored gaps per adjective without consulting FP32."""
    x = np.asarray(stored)
    i, j = np.triu_indices(len(x), 1)
    gaps = np.abs(x[i] - x[j])
    mask = np.zeros(gaps.shape, dtype=bool)
    ids = np.argsort(gaps, axis=0, kind="stable")[:3]
    np.put_along_axis(mask, ids, True, axis=0)
    return mask


def stats(cal, effects):
    out = {}
    for m in METHODS:
        thresholds = margins(cal[REF], cal[m])
        subset = stress_subset(effects[m])
        out[m] = dict(calibration=thresholds,
                      all={k: screen(effects[REF], effects[m], v) for k, v in thresholds.items()},
                      close={k: screen(effects[REF], effects[m], v, subset)
                             for k, v in thresholds.items()})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    original = (args.results / "fp16_readout_audit.json").read_bytes()
    if hashlib.sha256(original).hexdigest() != TINY_CAL_SHA:
        raise ValueError("unexpected Tiny calibration")
    original = json.loads(original)
    held_path = args.results / "heldout_readout_audit.json"
    base_path = args.results / "checkpoint_readout_transfer.json"
    held_raw, base_raw = held_path.read_bytes(), base_path.read_bytes()
    held = json.loads(held_raw)["grids"]
    bases = json.loads(base_raw)["sites"]
    previous_subjects = set(OLD_SUBJECTS)
    previous_words = {w for pair in OLD_PAIRS for w in pair}
    for g in original["grids"].values():
        previous_subjects.update(g["subjects"])
        previous_words.update(w for pair in g["pairs"] for w in pair)
    if previous_subjects.intersection(SUBJECTS) or previous_words.intersection(
        w for pair in PAIRS for w in pair
    ):
        raise ValueError("fresh prompt vocabulary overlaps prior grids")
    model = FrozenBert(*load_checkpoint(args.checkpoint / "model.safetensors",
                                        args.checkpoint / "vocab.txt"))
    if not set(SUBJECTS + tuple(w for pair in PAIRS for w in pair)) <= model.vocab.keys():
        raise ValueError("fresh vocabulary must consist of direct WordPiece tokens")
    cal = original["grids"]["original"]["effects"]
    fresh = {name: collect(model, text) for name, text in TEMPLATES.items()}
    out = dict(protocol="order-gap-margin-v1", checkpoint=MODEL, revision=REVISION,
               weights_sha256=WEIGHT_HASH, vocab_sha256=VOCAB_HASH,
               tiny_calibration_sha256=TINY_CAL_SHA,
               historical_sha256={held_path.name: hashlib.sha256(held_raw).hexdigest(),
                                  base_path.name: hashlib.sha256(base_raw).hexdigest()},
               numpy=np.__version__,
               subjects=SUBJECTS, pairs=PAIRS, templates=TEMPLATES, effects=fresh,
               fresh={k: stats(cal, v) for k, v in fresh.items()},
               historical_tiny={k: stats(cal, v["effects"]) for k, v in held.items()},
               historical_base={site: {k: stats(v["independent_local_calibration"]["effects"],
                                                g["effects"]) for k, g in v["heldout"].items()}
                                for site, v in bases.items()})
    args.out.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
