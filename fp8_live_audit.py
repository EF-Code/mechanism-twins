"""Compare FP8 and FP16 activation storage for the existing live BERT probes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import ml_dtypes
import numpy as np

from frozen_noise_audit import (FrozenBert, MODEL, REVISION, SUBJECTS as SUBJECTS_A,
                                VOCAB_HASH, WEIGHT_HASH, WORDS, load_checkpoint)
from live_precision_audit import captures, effect, summarize
from matched_storage_controls import PAIRS, SUBJECTS as SUBJECTS_B

FORMATS = {"e4m3fn": ml_dtypes.float8_e4m3fn, "e5m2": ml_dtypes.float8_e5m2}


def absmax_scale(absmax, dtype):
    """One FP32 scale per token; define a zero vector's scale as one."""
    largest = np.float32(ml_dtypes.finfo(dtype).max)
    return np.where(absmax > 0, absmax / largest, np.float32(1.0)).astype(np.float32)


def store_fp8(activation, dtype, scale):
    """Cast to FP8 and back; reject overflow beyond FP32 division tolerance."""
    peak = np.float32(ml_dtypes.finfo(dtype).max)
    normalized = activation / scale
    if not np.all(np.isfinite(normalized)) or np.any(np.abs(normalized) > np.nextafter(peak, np.float32(np.inf))):
        raise ValueError("activation exceeds FP8 range")
    encoded = np.clip(normalized, -peak, peak).astype(dtype)
    return encoded.astype(np.float32) * scale


def fp8_effect(model, recipient, donor, words, dtype, scaled):
    if scaled:
        norms = np.max(np.abs(recipient), axis=1, keepdims=True)
        # The pair shares one scale at the replaced position; the choice
        # uses only activation magnitudes, never the model's output scores.
        norms[4] = max(float(norms[4, 0]), float(np.max(np.abs(donor))))
        scales = absmax_scale(norms, dtype)
        site_scale = scales[4]
    else:
        scales = site_scale = np.float32(1.0)
    baseline = store_fp8(recipient, dtype, scales)
    patched = baseline.copy()
    patched[4] = store_fp8(donor, dtype, site_scale)
    return model.readout(patched, 8, words) - model.readout(baseline, 8, words)


def run_grid(model, subjects, pairs):
    shape = (len(subjects), len(pairs))
    modes = ["fp32", "fp16"] + [f"{fmt}_{kind}" for fmt in FORMATS for kind in ("raw", "scaled")]
    rows = {mode: np.empty(shape) for mode in modes}
    for i, subject in enumerate(subjects):
        for j, words in enumerate(pairs):
            recipient, donor = captures(model, subject, words)
            for mode in ("fp32", "fp16"):
                rows[mode][i, j] = effect(model, recipient, donor, words, mode, mode)
            for fmt, dtype in FORMATS.items():
                for kind in ("raw", "scaled"):
                    rows[f"{fmt}_{kind}"][i, j] = fp8_effect(
                        model, recipient, donor, words, dtype, scaled=(kind == "scaled"))
    reference = rows["fp32"]
    return {"subjects": subjects, "pairs": pairs, "live_slots": reference.size,
            "effects": {k: v.tolist() for k, v in rows.items()},
            "metrics_vs_fp32": {k: summarize(reference, v) for k, v in rows.items() if k != "fp32"}}


def screen_signs_and_orders(calibration, evaluation):
    """Exploratory margins from the original grid, evaluated on the disjoint grid."""
    candidates = [k for k in calibration["metrics_vs_fp32"] if k != "fp16"]
    chosen = min(candidates, key=lambda k: calibration["metrics_vs_fp32"][k]["rms"])
    margin = calibration["metrics_vs_fp32"][chosen]["max_absolute"]
    ref = np.asarray(evaluation["effects"]["fp32"])
    trial = np.asarray(evaluation["effects"][chosen])
    resolved = np.abs(trial) > margin
    i, j = np.triu_indices(ref.shape[0], 1)
    gap, ref_gap = trial[i] - trial[j], ref[i] - ref[j]
    order_resolved = np.abs(gap) > 2 * margin
    return {"chosen_fp8": chosen, "sign_margin": margin, "order_margin": 2 * margin,
            "sign_decisions": int(resolved.sum()), "sign_total": int(ref.size),
            "sign_disagreements": int((resolved & (np.sign(trial) != np.sign(ref))).sum()),
            "order_decisions": int(order_resolved.sum()), "order_total": int(gap.size),
            "order_disagreements": int((order_resolved & (np.sign(gap) != np.sign(ref_gap))).sum()),
            "evaluation_error_exceeds_margin": int((np.abs(trial - ref) > margin).sum())}


def run(model):
    original = run_grid(model, SUBJECTS_A, WORDS)
    disjoint = run_grid(model, SUBJECTS_B, PAIRS)
    return {"protocol": "frozen-bert-fp8-live-v1", "model": MODEL, "revision": REVISION,
            "weights_sha256": WEIGHT_HASH, "vocab_sha256": VOCAB_HASH,
            "numpy": np.__version__, "ml_dtypes": ml_dtypes.__version__,
            "new_identifying_slots": 0,
            "grids": {"original": original, "disjoint": disjoint},
            "exploratory_fp8_screen": screen_signs_and_orders(original, disjoint)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--vocab", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = run(FrozenBert(*load_checkpoint(args.weights, args.vocab)))
    args.output.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
