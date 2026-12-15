"""Time selective FP32 replay against exact cached and recomputed rankings."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from checkpoint_readout_transfer import TINY_CAL_SHA
from frozen_noise_audit import FrozenBert, REVISION, WEIGHT_HASH, load_checkpoint
from fp16_readout_audit import delta
from order_margin_audit import PAIRS, REF, SUBJECTS, TEMPLATES, collect, margins, tokens

DOSES = (1.0, 1 / 16, 1 / 64)


def capture_slots(model, template, dose):
    slots = []
    for subject in SUBJECTS:
        for words in PAIRS:
            recipient, site, mask = tokens(template, subject, words[0])
            donor, other_site, other_mask = tokens(template, subject, words[1])
            if (site, mask) != (other_site, other_mask):
                raise ValueError("unaligned patch")
            idle = model.capture(recipient)
            active = idle.copy()
            target = model.capture(donor)[site]
            active[site] = target if dose == 1 else idle[site] + np.float32(dose) * (target - idle[site])
            slots.append((idle, active, mask, words))
    return slots


def exact_effect(model, slot):
    idle, active, mask, words = slot
    return delta([model.logits(idle, mask, words), model.logits(active, mask, words)], "fp32")


def rank(effects, i, j):
    return np.sign(effects[i] - effects[j])


def selective(model, slots, half, margin, i, j):
    gaps = half[i].astype(np.float32) - half[j].astype(np.float32)
    uncertain_rows, cols = np.where(np.abs(gaps) <= margin)
    result = np.sign(gaps)
    width = half.shape[1]
    a = i[uncertain_rows] * width + cols
    b = j[uncertain_rows] * width + cols
    unique = np.unique(np.concatenate((a, b)))
    replay = {idx: exact_effect(model, slots[idx]) for idx in unique}
    result[uncertain_rows, cols] = np.sign([replay[x] - replay[y] for x, y in zip(a, b, strict=True)])
    return result, len(unique)


def measure(operations, expected, repeats):
    methods = tuple(operations)
    samples = {name: [] for name in methods}
    counts = {}
    for attempt in range(-2, repeats):
        offset = attempt % len(methods)
        for name in methods[offset:] + methods[:offset]:
            start = perf_counter_ns()
            actual, count = operations[name]()
            end = perf_counter_ns()
            if not np.array_equal(actual, expected):
                raise ValueError(f"{name} disagrees with the reference")
            if name in counts and counts[name] != count:
                raise ValueError(f"{name} recomputation count changed")
            counts[name] = count
            if attempt >= 0:
                samples[name].append((end - start) / 1e6)
    return {name: {"median_ms": median(ms), "samples_ms": ms, "recomputed_slots": counts[name]}
            for name, ms in samples.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--calibration", type=Path, default=Path("results/fp16_readout_audit.json"))
    p.add_argument("--repeats", type=int, default=11)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.repeats < 3:
        p.error("at least three repeats are required")
    raw = a.calibration.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TINY_CAL_SHA:
        raise ValueError("unexpected calibration")
    calibration = json.loads(raw)["grids"]["original"]
    m = FrozenBert(*load_checkpoint(a.checkpoint / "model.safetensors", a.checkpoint / "vocab.txt"))
    i, j = np.triu_indices(len(SUBJECTS), 1)
    shape = (len(SUBJECTS), len(PAIRS))
    result = {}
    for dose in DOSES:
        cal = collect(m, TEMPLATES["original"], subjects=calibration["subjects"],
                      pairs=calibration["pairs"], dose=dose)
        margin = margins(cal[REF], np.asarray(cal[REF], dtype=np.float16).astype(np.float32))["gap"]
        # Use binary32 cached effects for the fair simple cache baseline;
        # measure() checks that their orders match the wide reference.
        batches = [capture_slots(m, template, dose) for template in TEMPLATES.values()]
        wide = [np.array([exact_effect(m, x) for x in slots]).reshape(shape) for slots in batches]
        truth = np.stack([rank(x, i, j) for x in wide])
        fp32 = [x.astype(np.float32) for x in wide]
        half = [x.astype(np.float16) for x in wide]
        if not all(np.isfinite(x).all() for x in half):
            raise ValueError("non-finite half cache")

        def replay():
            output = [selective(m, s, h, margin, i, j) for s, h in zip(batches, half, strict=True)]
            return np.stack([x[0] for x in output]), sum(x[1] for x in output)

        def full():
            return np.stack([rank(np.array([exact_effect(m, x) for x in slots]).reshape(shape), i, j)
                             for slots in batches]), sum(map(len, batches))

        def cached():
            return np.stack([rank(x, i, j) for x in fp32]), 0

        result[str(dose)] = dict(margin=margin, orders=truth.size,
                                half_effect_bytes=sum(x.nbytes for x in half),
                                fp32_effect_bytes=sum(x.nbytes for x in fp32),
                                captured_activation_bytes=sum(x[0].nbytes + x[1].nbytes
                                                              for s in batches for x in s),
                                timings=measure({"selective": replay, "full": full, "cached": cached},
                                                truth, a.repeats))
    a.out.write_text(json.dumps(dict(protocol="cached-activation-replay-v1", revision=REVISION,
                                     weights_sha256=WEIGHT_HASH, calibration_sha256=TINY_CAL_SHA,
                                     numpy=np.__version__, machine=platform.machine(),
                                     repeats=a.repeats, doses=result), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
