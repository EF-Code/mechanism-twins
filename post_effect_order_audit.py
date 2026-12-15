"""Audit tie-only replay for a single cast of completed patch effects."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from checkpoint_readout_transfer import TINY_CAL_SHA
from frozen_noise_audit import MODEL, REVISION, VOCAB_HASH, WEIGHT_HASH, FrozenBert, load_checkpoint
from order_margin_audit import (
    OLD_PAIRS, OLD_SUBJECTS, PAIRS as PREVIOUS_PAIRS, REF, SUBJECTS as PREVIOUS_SUBJECTS,
    TEMPLATES as PREVIOUS_TEMPLATES, collect, margins, screen,
)

SUBJECTS = (
    "desert", "harbor", "tunnel", "cabin", "factory", "palace", "station", "airport",
    "castle", "temple", "tower", "subway", "church", "island", "cottage", "alley",
)
PAIRS = (
    ("wet", "dry"), ("empty", "crowded"), ("soft", "hard"), ("wide", "narrow"),
    ("rural", "urban"), ("visible", "hidden"), ("tall", "short"), ("young", "old"),
    ("light", "heavy"), ("flat", "steep"), ("rich", "poor"), ("public", "private"),
)
TEMPLATES = {
    "report": "[CLS] observers called the {subject} {word} . their report said it was [MASK] . [SEP]",
    "quotation": "[CLS] the {subject} was described as {word} . the exact term was [MASK] . [SEP]",
    "contrast": "[CLS] although the area changed , the {subject} stayed {word} and still felt [MASK] . [SEP]",
}
DOSES = (1.0, 1 / 16, 1 / 64)
EARLY_CAST = "fp16_activation__fp16_delta"


def stored_effects(reference):
    """One order-preserving cast; reject unsupported or non-finite caches."""
    reference = np.asarray(reference, dtype=np.float64)
    if not np.isfinite(reference).all():
        raise ValueError("non-finite source effects")
    with np.errstate(over="ignore"):
        half = reference.astype(np.float16)
    if not np.isfinite(half).all():
        raise ValueError("non-finite half cache")
    return half.astype(np.float32)


def verify_freshness(cal):
    subjects = set(PREVIOUS_SUBJECTS) | set(OLD_SUBJECTS)
    words = {w for pair in (*PREVIOUS_PAIRS, *OLD_PAIRS) for w in pair}
    for g in cal["grids"].values():
        subjects.update(g["subjects"])
        words.update(w for pair in g["pairs"] for w in pair)
    if subjects.intersection(SUBJECTS) or words.intersection(w for pair in PAIRS for w in pair):
        raise ValueError("test vocabulary overlaps earlier grids")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration", type=Path, default=Path("results/fp16_readout_audit.json"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    raw = a.calibration.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TINY_CAL_SHA:
        raise ValueError("unexpected calibration")
    calibration = json.loads(raw)
    verify_freshness(calibration)
    original = calibration["grids"]["original"]
    model = FrozenBert(*load_checkpoint(a.checkpoint / "model.safetensors", a.checkpoint / "vocab.txt"))
    if not set(SUBJECTS + tuple(w for pair in PAIRS for w in pair)) <= model.vocab.keys():
        raise ValueError("test vocabulary must consist of direct WordPiece tokens")
    result = {}
    for dose in DOSES:
        local = collect(model, PREVIOUS_TEMPLATES["original"], subjects=original["subjects"],
                        pairs=original["pairs"], dose=dose)
        margin = margins(local[REF], stored_effects(local[REF]))["gap"]
        grids = {}
        for name, template in TEMPLATES.items():
            effects = collect(model, template, subjects=SUBJECTS, pairs=PAIRS, dose=dose)
            reference = effects[REF]
            half = stored_effects(reference)
            tie_only = screen(reference, half, 0.0)
            if tie_only["wrong"]:
                raise AssertionError("single final quantization reversed an order")
            grids[name] = dict(reference=reference, early_cast=effects[EARLY_CAST], final_cast=half.tolist(),
                               gap_gate=screen(reference, half, margin), tie_only=tie_only,
                               early_cast_tie_only=screen(reference, effects[EARLY_CAST], 0.0))
        result[str(dose)] = dict(margin=margin, templates=grids)
    a.out.write_text(json.dumps(dict(protocol="post-effect-order-v1", model=MODEL, revision=REVISION,
                                     weights_sha256=WEIGHT_HASH, vocab_sha256=VOCAB_HASH,
                                     calibration_sha256=TINY_CAL_SHA, numpy=np.__version__,
                                     subjects=SUBJECTS, pairs=PAIRS, templates=TEMPLATES,
                                     doses=result), separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
