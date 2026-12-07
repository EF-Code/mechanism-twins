"""Exhaustive causal controls for two observationally equivalent classifiers."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

CHANNELS = ("rule", "shortcut")


@dataclass(frozen=True)
class Example:
    a: int
    b: int
    s: int

    @property
    def label(self) -> int:
        return self.a ^ self.b

    def hidden(self) -> tuple[int, int]:
        # Fixed ReLU encoder: |a-b| for binary inputs, identity for s.
        parity = max(0, self.a - self.b) + max(0, self.b - self.a)
        return 2 * parity - 1, 2 * self.s - 1


def split() -> tuple[list[Example], list[Example]]:
    rows = [Example(*bits) for bits in itertools.product((0, 1), repeat=3)]
    return [x for x in rows if x.s == x.label], [x for x in rows if x.s != x.label]


@dataclass(frozen=True)
class Classifier:
    routing: tuple[float, float]
    scale: float

    def logit(self, hidden: tuple[int, int]) -> float:
        return self.scale * sum(w * h for w, h in zip(self.routing, hidden))

    def predict(self, x: Example) -> int:
        return int(self.logit(x.hidden()) >= 0)


def fit_scale(rows: list[Example], steps: int = 200, rate: float = 0.1) -> float:
    """Fit the shared scalar logistic readout using only concordant rows."""
    scale = 0.0
    for _ in range(steps):
        gradient = 0.0
        for x in rows:
            label = x.label
            hidden_rule, _ = x.hidden()
            probability = 1 / (1 + math.exp(-scale * hidden_rule))
            gradient += (probability - label) * hidden_rule
        scale -= rate * gradient / len(rows)
    return scale


def patch(recipient: Example, donor: Example, channel: int) -> tuple[int, int]:
    hidden = list(recipient.hidden())
    hidden[channel] = donor.hidden()[channel]
    return (hidden[0], hidden[1])


def effects(model: Classifier, rows: list[Example], opposite: bool) -> dict[str, dict]:
    pairs = [(r, d) for r in rows for d in rows if (r.label != d.label) == opposite]
    output = {}
    for i, name in enumerate(CHANNELS):
        deltas, flips = [], 0
        for r, d in pairs:
            before = model.logit(r.hidden())
            after = model.logit(patch(r, d, i))
            deltas.append(abs(after - before))
            flips += int((after >= 0) != (before >= 0))
        output[name] = {
            "pairs": len(pairs),
            "flips": flips,
            "mean_absolute_logit_change": round(sum(deltas) / len(pairs), 9),
        }
    return output


def evaluate() -> dict:
    concordant, discordant = split()
    scale = fit_scale(concordant)
    models = {
        "rule_only": Classifier((1, 0), scale),
        "shortcut_only": Classifier((0, 1), scale),
        "mixed_control": Classifier((0.75, 0.25), scale),
    }
    signatures = {tuple(m.logit(x.hidden()) for x in concordant) for m in models.values()}
    results = {}
    for name, model in models.items():
        results[name] = {
            "concordant_correct": sum(model.predict(x) == x.label for x in concordant),
            "discordant_correct": sum(model.predict(x) == x.label for x in discordant),
            "opposite_label_patches": effects(model, concordant, opposite=True),
            "same_label_patches": effects(model, concordant, opposite=False),
        }
    return {
        "protocol": "controlled-xor-v0.1",
        "concordant_examples": len(concordant),
        "discordant_examples": len(discordant),
        "all_concordant_logits_equal": len(signatures) == 1,
        "fitted_readout_scale": round(scale, 9),
        "models": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write JSON to a file instead of stdout.")
    args = parser.parse_args()
    payload = json.dumps(evaluate(), indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
