"""Measure live BERT-Tiny patch effects against FP32 at fixed patch sites."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from frozen_noise_audit import (FrozenBert, MODEL, REVISION, SUBJECTS as SUBJECTS_A,
                                VOCAB_HASH, WEIGHT_HASH, WORDS, load_checkpoint, roundtrip)
from matched_storage_controls import PAIRS, SUBJECTS as SUBJECTS_B


def captures(model, subject, words):
    def prompt(word):
        return ("[CLS]", "the", subject, "was", word, ".", "it", "was", "[MASK]", ".", "[SEP]")
    return model.capture(prompt(words[0])), model.capture(prompt(words[1]))[4]


def effect(model, recipient, donor, words, site_storage, other_storage):
    idle = roundtrip(recipient, other_storage)
    idle[4] = roundtrip(recipient[4], site_storage)
    patched = idle.copy()
    patched[4] = roundtrip(donor, site_storage)
    return model.readout(patched, 8, words) - model.readout(idle, 8, words)


def split_error(reference, site, other, full):
    return site - reference, other - reference, full - site - other + reference


def summarize(reference, full):
    reference = np.asarray(reference)
    full = np.asarray(full)
    if reference.shape != full.shape or reference.ndim != 2:
        raise ValueError("expected aligned subject-by-adjective grids")
    delta = full - reference
    rel = np.abs(delta[reference != 0] / reference[reference != 0])
    sign_reversals = (np.sign(full) == -np.sign(reference)) & (reference != 0)
    eligible = inversions = new_ties = 0
    inversion_cells = []
    for i, j in zip(*np.triu_indices(reference.shape[0], 1)):
        rsign = np.sign(reference[i] - reference[j])
        sign = np.sign(full[i] - full[j])
        diff = rsign != 0
        eligible += int(np.count_nonzero(diff))
        reversed_order = diff & (sign == -rsign)
        inversions += int(np.count_nonzero(reversed_order))
        inversion_cells.extend([int(i), int(j), int(k)] for k in np.flatnonzero(reversed_order))
        new_ties += int(np.count_nonzero(diff & (sign == 0)))
    idx = np.unravel_index(np.argmax(np.abs(delta)), delta.shape)
    return {
        "rms": rms(delta), "mean_signed": float(delta.mean()),
        "p95_absolute": float(np.quantile(np.abs(delta), .95)),
        "max_absolute": float(np.max(np.abs(delta))),
        "max_absolute_cell": [int(i) for i in idx],
        "sign_reversals": int(sign_reversals.sum()),
        "nonzero_reference_effects": int(np.count_nonzero(reference)),
        "nonzero_reference_became_zero": int(np.count_nonzero((reference != 0) & (full == 0))),
        "zero_reference_became_nonzero": int(np.count_nonzero((reference == 0) & (full != 0))),
        "relative_error_denominator": int(rel.size),
        "max_relative_nonzero": float(rel.max()) if rel.size else None,
        "over_ten_pct_relative": int(np.count_nonzero(rel > .1)),
        "within_adjective_subject_inversions": inversions,
        "inversion_cells": inversion_cells,
        "within_adjective_subject_new_ties": new_ties,
        "within_adjective_subject_comparisons": eligible,
    }


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def run_grid(model, subjects, pairs):
    dims = (len(subjects), len(pairs))
    fp32 = np.empty(dims)
    store = {mode: np.empty((*dims, 3)) for mode in ("fp16", "bf16")}
    for i, subject in enumerate(subjects):
        for j, words in enumerate(pairs):
            recipient, donor = captures(model, subject, words)
            fp32[i, j] = effect(model, recipient, donor, words, "fp32", "fp32")
            for mode, x in store.items():
                x[i, j] = [effect(model, recipient, donor, words, mode, "fp32"),
                           effect(model, recipient, donor, words, "fp32", mode),
                           effect(model, recipient, donor, words, mode, mode)]
    result = {}
    for mode, x in store.items():
        site, other, full = x.transpose(2, 0, 1)
        a, b, c = split_error(fp32, site, other, full)
        z = summarize(fp32, full)
        u, v = z["max_absolute_cell"]
        j, k = np.unravel_index(np.argmin(np.abs(fp32)), dims)
        z["inversion_cases"] = [{"subjects": [subjects[a], subjects[b]], "words": pairs[k],
                                 "fp32_gap": float(fp32[a,k]-fp32[b,k]),
                                 "stored_gap": float(full[a,k]-full[b,k])}
                                for a,b,k in z["inversion_cells"]]
        z.update({
            "rms_error_by_component": {"patch_site_only": rms(a), "other_sites_only": rms(b),
                                       "interaction": rms(c)},
            "max_absolute_case": {"subject": subjects[u], "words": pairs[v],
                                  "fp32": float(fp32[u, v]), "stored": float(full[u, v])},
            "smallest_fp32_effect_case": {"subject": subjects[j], "words": pairs[k],
                                          "fp32": float(fp32[j, k]), "stored": float(full[j, k])},
            "site_only_effects": site.tolist(), "other_sites_only_effects": other.tolist(),
            "full_storage_effects": full.tolist(),
        })
        result[mode] = z
    return {"subjects": subjects, "pairs": pairs, "live_slots": len(subjects)*len(pairs),
            "fp32_effects": fp32.tolist(), "by_storage": result}


def run(model):
    return {"protocol": "frozen-bert-live-precision-v1", "checkpoint": MODEL,
            "revision": REVISION, "weights_sha256": WEIGHT_HASH, "vocab_sha256": VOCAB_HASH,
            "numpy": np.__version__, "new_identifying_slots": 0,
            "grids": {"original": run_grid(model, SUBJECTS_A, WORDS),
                      "disjoint": run_grid(model, SUBJECTS_B, PAIRS)}}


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

