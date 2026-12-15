"""Test full-dose and dose-local order gates on small frozen BERT patches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from checkpoint_readout_transfer import TINY_CAL_SHA
from frozen_noise_audit import MODEL, REVISION, VOCAB_HASH, WEIGHT_HASH, FrozenBert, load_checkpoint
from order_margin_audit import PAIRS, SUBJECTS, TEMPLATES, collect, stats

DOSES = (1 / 16, 1 / 64)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration", type=Path, default=Path("results/fp16_readout_audit.json"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    raw = a.calibration.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TINY_CAL_SHA:
        raise ValueError("unexpected full-dose Tiny calibration")
    original = json.loads(raw)["grids"]["original"]
    m = FrozenBert(*load_checkpoint(a.checkpoint / "model.safetensors", a.checkpoint / "vocab.txt"))
    result = {}
    for d in DOSES:
        local = collect(m, TEMPLATES["original"], subjects=original["subjects"],
                        pairs=original["pairs"], dose=d)
        h = {name: collect(m, template, dose=d) for name, template in TEMPLATES.items()}
        result[str(d)] = dict(local_calibration=local, effects=h,
                              full_dose_gate={k: stats(original["effects"], v) for k, v in h.items()},
                              dose_local_gate={k: stats(local, v) for k, v in h.items()})
    report = dict(protocol="bert-tiny-dose-margin-v1", model=MODEL, revision=REVISION,
                  weights_sha256=WEIGHT_HASH, vocab_sha256=VOCAB_HASH, numpy=np.__version__,
                  calibration_sha256=TINY_CAL_SHA, subjects=SUBJECTS, pairs=PAIRS,
                  templates=TEMPLATES, doses=result)
    a.out.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
