"""Score-storage audit on live, frozen BERT-Tiny patch effects."""
import argparse
import json
from pathlib import Path

import numpy as np

from blind_discrimination import rank_losses
from frozen_noise_audit import MODEL, REVISION, VOCAB_HASH, WEIGHT_HASH, FrozenBert, load_checkpoint
from mechanism_score_audit import fp16
from order_margin_audit import REF, collect
from post_effect_order_audit import DOSES, TEMPLATES as CANDIDATES

SUBJECTS = (
    "workshop", "warehouse", "barn", "fort", "gym", "lobby", "lounge", "diner",
    "pub", "garage", "basement", "porch", "nursery", "studio", "villa", "chapel",
    "fortress", "dock", "beach", "forest", "valley", "meadow", "farm", "park",
)
PAIRS = (
    ("bright", "dark"), ("quiet", "loud"), ("clean", "dirty"), ("calm", "rough"),
    ("safe", "dangerous"), ("dry", "damp"), ("long", "short"), ("cool", "hot"),
    ("large", "small"), ("new", "old"), ("nice", "awful"), ("plain", "fancy"),
)
OBSERVED = {
    "visitor": "[CLS] a visitor said the {subject} was {word} . to her it seemed [MASK] . [SEP]",
    "account": "[CLS] the {subject} appeared {word} . a second account said it felt [MASK] . [SEP]",
    "description": "[CLS] the first description called the {subject} {word} . the next called it [MASK] . [SEP]",
}


def decision(losses):
    """Exact argmin as a set, including genuine ties."""
    return tuple(np.flatnonzero(losses == losses.min()))


def screened(losses):
    half = fp16(losses)
    if not np.isfinite(half).all():
        return None
    group = decision(half)
    return group if len(group) == 1 else None


def compare(pred, obs, live_activation):
    losses = rank_losses(pred, obs)
    exact = decision(losses)
    early = rank_losses(fp16(pred).astype(np.float32), fp16(obs).astype(np.float32))
    live = rank_losses(*live_activation)
    later = screened(losses)
    return (int(decision(early) != exact), int(decision(live) != exact),
            int(later is None), int(later is not None and later != exact))


def run(model):
    words = (*SUBJECTS, *(w for pair in PAIRS for w in pair))
    if not set(words) <= model.vocab.keys():
        raise ValueError(f"expected direct tokens, missing {set(words) - model.vocab.keys()}")
    totals = {}
    for dose in DOSES:
        panels = {name: collect(model, text, subjects=SUBJECTS, pairs=PAIRS, dose=dose)
                  for name, text in (CANDIDATES | OBSERVED).items()}
        for name in OBSERVED:
            def values(method):
                predicted = np.stack([panels[n][method] for n in CANDIDATES], axis=-1)
                observed = np.asarray(panels[name][method])
                return predicted.astype(np.float32), observed.astype(np.float32)

            x, y = values(REF)
            x16, y16 = values("fp16_activation__fp32")
            for width in (4, 12):
                rows = []
                for i in range(len(SUBJECTS)):
                    for start in range(0, len(PAIRS), width):
                        sl = slice(start, start + width)
                        rows.append(compare(x[i, sl], y[i, sl], (x16[i, sl], y16[i, sl])))
                totals[f"{dose}/{name}/{width}"] = dict(zip(
                    ("cases", "rounded_effect_changes", "activation_cast_changes",
                     "final_score_replays", "wrong_accepted"), [len(rows), *np.sum(rows, axis=0).tolist()]))
    return dict(protocol="bert-effect-score-storage-v1", model=MODEL, revision=REVISION,
                weights_sha256=WEIGHT_HASH, vocab_sha256=VOCAB_HASH, numpy=np.__version__,
                subjects=SUBJECTS, pairs=PAIRS, candidates=CANDIDATES, observed=OBSERVED, totals=totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    model = FrozenBert(*load_checkpoint(a.checkpoint / "model.safetensors", a.checkpoint / "vocab.txt"))
    a.out.write_text(json.dumps(run(model), indent=2, allow_nan=False) + "\n")
