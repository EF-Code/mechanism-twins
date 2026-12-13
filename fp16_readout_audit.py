"""Isolate where FP16 storage changes a live patch decision on frozen BERT-Tiny."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy

from frozen_noise_audit import (
    FrozenBert, MODEL, REVISION, SUBJECTS as ORIGINAL, VOCAB_HASH, WEIGHT_HASH,
    WORDS, load_checkpoint, roundtrip,
)
from live_precision_audit import captures, summarize
from matched_storage_controls import PAIRS, SUBJECTS as DISJOINT

STORAGE = ("fp32", "fp16")
LAYOUTS = ("fp32", "fp16_logits", "fp16_contrasts", "fp16_delta")


def store_half(values):
    # Preserve the established FP32 evaluation semantics after expanding storage.
    with np.errstate(over="ignore", invalid="ignore"):
        stored = np.asarray(values, dtype=np.float16).astype(np.float32)
    if not np.all(np.isfinite(stored)):
        raise ValueError("non-finite FP16 readout")
    return stored


def delta(logits, layout):
    """Rows are baseline/patched; columns are positive/negative logits."""
    rows = np.asarray(logits, dtype=np.float32)
    if rows.shape != (2, 2) or not np.all(np.isfinite(rows)):
        raise ValueError("expected finite baseline/patched pairs of token logits")
    if layout == "fp16_logits":
        rows = store_half(rows)
    contrast = rows[:, 0] - rows[:, 1]
    if layout == "fp16_contrasts":
        contrast = store_half(contrast)
    elif layout not in ("fp32", "fp16_logits", "fp16_delta"):
        raise ValueError(f"unsupported layout: {layout}")
    # Match the original readout: one FP32 contrast, then difference in
    # Python float. Encoding the effect is a separate step.
    effect = float(contrast[1]) - float(contrast[0])
    return float(store_half(effect)) if layout == "fp16_delta" else effect


def collect(model, subjects, pairs):
    streams = {storage: np.empty((len(subjects), len(pairs), 2, 2), dtype=np.float32)
               for storage in STORAGE}
    for i, subject in enumerate(subjects):
        for j, words in enumerate(pairs):
            recipient, donor = captures(model, subject, words)
            for storage, values in streams.items():
                idle = roundtrip(recipient, storage)
                patched = idle.copy()
                patched[4] = roundtrip(donor, storage)
                values[i, j] = [model.logits(idle, 8, words), model.logits(patched, 8, words)]
    shaped = {}
    for storage, values in streams.items():
        for layout in LAYOUTS:
            shaped[f"{storage}_activation__{layout}"] = np.array(
                [delta(row, layout) for row in values.reshape(-1, 2, 2)]
            ).reshape(len(subjects), len(pairs))
    reference = shaped["fp32_activation__fp32"]
    return {
        "subjects": list(subjects), "pairs": [list(pair) for pair in pairs],
        "live_slots": int(reference.size),
        "token_logits": {k: v.tolist() for k, v in streams.items()},
        "effects": {k: v.tolist() for k, v in shaped.items()},
        "metrics_vs_fp32": {k: summarize(reference, v) for k, v in shaped.items()},
    }


def sweep_gate(original, disjoint, method):
    cal = original["metrics_vs_fp32"][method]["max_absolute"]
    ref = np.asarray(disjoint["effects"]["fp32_activation__fp32"])
    trial = np.asarray(disjoint["effects"][method])
    i, j = np.triu_indices(ref.shape[0], 1)
    gaps = trial[i] - trial[j]
    reference_gaps = ref[i] - ref[j]
    hit_sign = np.abs(trial) > cal
    hit_order = np.abs(gaps) > 2 * cal
    return {
        "method": method, "sign_threshold": cal, "order_threshold": 2 * cal,
        "signs_screened": int(hit_sign.sum()), "signs_total": int(ref.size),
        "sign_disagreements": int((hit_sign & (np.sign(trial) != np.sign(ref))).sum()),
        "orders_screened": int(hit_order.sum()), "orders_total": int(gaps.size),
        "order_disagreements": int((hit_order & (np.sign(gaps) != np.sign(reference_gaps))).sum()),
        "held_errors_above_calibration_max": int((np.abs(trial-ref) > cal).sum()),
    }


def run(model):
    original = collect(model, ORIGINAL, WORDS)
    disjoint = collect(model, DISJOINT, PAIRS)
    return {
        "protocol": "frozen-bert-fp16-readout-audit-v1",
        "checkpoint": MODEL, "revision": REVISION, "weights_sha256": WEIGHT_HASH,
        "vocab_sha256": VOCAB_HASH, "numpy": np.__version__, "scipy": scipy.__version__,
        "new_identifying_slots": 0,
        "grids": {"original": original, "disjoint": disjoint},
        "descriptive_gate_original_to_disjoint": [
            sweep_gate(original, disjoint, f"fp16_activation__{kind}") for kind in LAYOUTS
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(FrozenBert(*load_checkpoint(args.weights, args.vocab)))
    args.output.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
