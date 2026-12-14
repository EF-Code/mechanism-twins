"""Test the frozen FP16 readout policy under lexical and template shift."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fp16_readout_audit import LAYOUTS, STORAGE, delta, sweep_gate
from frozen_noise_audit import FrozenBert, MODEL, REVISION, load_checkpoint, roundtrip
from live_precision_audit import summarize

SUBJECTS = ("lecture", "journey", "camera", "dinner", "concert", "trial")
PAIRS = (("tidy", "messy"), ("simple", "complex"), ("bright", "dull"),
         ("fresh", "stale"), ("warm", "cold"), ("quiet", "noisy"),
         ("pleasant", "unpleasant"), ("clear", "confusing"))
TEMPLATES = {
    "original_syntax": "[CLS] the {subject} was {word} . it was [MASK] . [SEP]",
    "shifted_syntax": "[CLS] the {subject} seemed {word} . overall , it felt [MASK] . [SEP]",
}
METHODS = {s + "_activation__" + l for s in STORAGE for l in LAYOUTS}
REF = "fp32_activation__fp32"


def tokens(template, subject, word):
    sequence = template.format(subject=subject, word=word).split()
    if sequence.count("[MASK]") != 1 or sequence.count(word) != 1:
        raise ValueError("capture prefix must identify one donor site and one mask")
    return sequence, sequence.index(word), sequence.index("[MASK]")


def collect(model, template):
    shape = (len(SUBJECTS), len(PAIRS), 2, 2)
    endpoints = {s: np.empty(shape, dtype=np.float32) for s in STORAGE}
    for i, subject in enumerate(SUBJECTS):
        for j, pair in enumerate(PAIRS):
            receive, site, mask = tokens(template, subject, pair[0])
            give, other_site, other_mask = tokens(template, subject, pair[1])
            if (site, mask) != (other_site, other_mask):
                raise ValueError("misaligned donor positions")
            recipient = model.capture(receive)
            donor = model.capture(give)[site]
            for s in STORAGE:
                baseline = roundtrip(recipient, s)
                patch = baseline.copy()
                patch[site] = roundtrip(donor, s)
                endpoints[s][i, j] = [model.logits(baseline, mask, pair),
                                       model.logits(patch, mask, pair)]
    values = {s + "_activation__" + l: np.asarray([
        delta(row, l) for row in endpoints[s].reshape(-1, 2, 2)
    ]).reshape(shape[:2]) for s in STORAGE for l in LAYOUTS}
    reference = values[REF]
    return {"effects": {k: v.tolist() for k, v in values.items()},
            "token_logits": {k: v.tolist() for k, v in endpoints.items()},
            "metrics_vs_fp32": {k: summarize(reference, v) for k, v in values.items()}}


def evaluate(model, earlier):
    if earlier["checkpoint"] != MODEL or earlier["revision"] != REVISION:
        raise ValueError("fixed gate belongs to another checkpoint")
    original = earlier["grids"]["original"]
    disjoint = earlier["grids"]["disjoint"]
    heldout_nouns = {x for g in (original, disjoint) for x in g["subjects"]}
    heldout_words = {x for g in (original, disjoint) for p in g["pairs"] for x in p}
    if set(SUBJECTS) & heldout_nouns or {x for p in PAIRS for x in p} & heldout_words:
        raise ValueError("held-out grid overlaps a calibration grid")
    old = original["metrics_vs_fp32"]
    other = disjoint["metrics_vs_fp32"]
    pooled = {"metrics_vs_fp32": {k: {"max_absolute": max(
        old[k]["max_absolute"], other[k]["max_absolute"]
    )} for k in METHODS}}
    out = {}
    for name, text in TEMPLATES.items():
        grid = collect(model, text)
        grid["published_gate"] = {k: sweep_gate(original, grid, k) for k in sorted(METHODS)}
        grid["pooled_old_gate"] = {k: sweep_gate(pooled, grid, k) for k in sorted(METHODS)}
        out[name] = grid
    return {"protocol": "readout-transfer-lexical-template-v1",
            "checkpoint": MODEL, "revision": REVISION,
            "subjects": SUBJECTS, "pairs": PAIRS, "templates": TEMPLATES,
            "new_slots": len(SUBJECTS) * len(PAIRS) * len(TEMPLATES), "grids": out}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--vocab", type=Path, required=True)
    p.add_argument("--calibration", type=Path, default=Path("results/fp16_readout_audit.json"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    calibration = a.calibration.read_bytes()
    result = evaluate(FrozenBert(*load_checkpoint(a.weights, a.vocab)), json.loads(calibration))
    result["calibration_sha256"] = hashlib.sha256(calibration).hexdigest()
    a.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
