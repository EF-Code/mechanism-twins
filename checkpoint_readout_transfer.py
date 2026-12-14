"""Validate frozen FP16 screening on BERT-Base at two patch depths."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import scipy

from fp16_readout_audit import collect as original_grid, sweep_gate
from frozen_noise_audit import FrozenBert, SUBJECTS as CAL_SUBJECTS, VOCAB_HASH, WORDS
from heldout_readout_audit import PAIRS, SUBJECTS, TEMPLATES, collect

CHECKPOINT = "google-bert/bert-base-uncased"
REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
WEIGHT_HASH = "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3"
TINY_CAL_SHA = "ba19cf01fc5641fd19e005e24a0e0713fa3b79f26f56efc9a08ba050a250130f"
METHODS = tuple("fp16_activation__" + layout for layout in (
    "fp32", "fp16_logits", "fp16_contrasts", "fp16_delta"
))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_base(root):
    weights = root / "model.safetensors"
    vocab_path = root / "vocab.txt"
    if digest(weights) != WEIGHT_HASH or digest(vocab_path) != VOCAB_HASH:
        raise ValueError("BERT-Base weights or vocabulary do not match the pinned artifact")
    config = json.loads((root / "config.json").read_text())
    expected = {"model_type": "bert", "position_embedding_type": "absolute",
                "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
                "intermediate_size": 3072, "layer_norm_eps": 1e-12,
                "hidden_act": "gelu", "vocab_size": 30522}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("unexpected model geometry or inference configuration")
    with weights.open("rb") as stream:
        n, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(n))
    data = np.memmap(weights, mode="r", offset=8+n, dtype=np.uint8)
    parameters = {}
    for key, spec in header.items():
        if key == "__metadata__":
            continue
        if key == "bert.embeddings.position_ids" and spec["dtype"] == "I64":
            continue
        if spec["dtype"] != "F32":
            raise ValueError(f"unexpected dtype for {key}")
        begin, end = spec["data_offsets"]
        if not 0 <= begin <= end <= data.size or end - begin != 4 * int(np.prod(spec["shape"])):
            raise ValueError(f"invalid Safetensors offsets for {key}")
        if key.endswith(".LayerNorm.gamma"):
            key = key[:-len("gamma")] + "weight"
        elif key.endswith(".LayerNorm.beta"):
            key = key[:-len("beta")] + "bias"
        if key in parameters:
            raise ValueError(f"duplicate normalized tensor name {key}")
        parameters[key] = data[begin:end].view("<f4").reshape(spec["shape"])
    vocab = {token: i for i, token in enumerate(vocab_path.read_text().splitlines())}
    embedding = parameters["bert.embeddings.word_embeddings.weight"]
    if embedding.shape != (len(vocab), config["hidden_size"]):
        raise ValueError("embedding and vocabulary geometry disagree")
    for i in range(config["num_hidden_layers"]):
        if parameters[f"bert.encoder.layer.{i}.attention.self.query.weight"].shape != (768, 768):
            raise ValueError(f"incorrect shape in BERT block {i}")
    return FrozenBert(parameters, vocab, layers=config["num_hidden_layers"],
                      heads=config["num_attention_heads"],
                      layer_norm_eps=config["layer_norm_eps"])


class PatchSite:
    """Keep capture and resumption aligned at one encoder boundary."""
    def __init__(self, model, after):
        self.model = model
        self.after = after

    def capture(self, tokens):
        return self.model.capture(tokens, through=self.after)

    def logits(self, x, mask, output_tokens):
        return self.model.logits(x, mask, output_tokens, after=self.after)


def evaluate(model, tiny):
    from frozen_noise_audit import MODEL as TINY_MODEL, REVISION as TINY_REV
    if (tiny["checkpoint"], tiny["revision"]) != (TINY_MODEL, TINY_REV):
        raise ValueError("unexpected frozen Tiny calibration")
    published = tiny["grids"]["original"]
    if (published["subjects"], published["pairs"]) != (
            list(CAL_SUBJECTS), [list(x) for x in WORDS]):
        raise ValueError("unexpected Tiny calibration grid")
    sites = {}
    for layer in (1, 11):
        view = PatchSite(model, layer)
        local = original_grid(view, CAL_SUBJECTS, WORDS)
        heldout = {}
        for syntax, template in TEMPLATES.items():
            grid = collect(view, template)
            grid["tiny_gate"] = {k: sweep_gate(published, grid, k) for k in METHODS}
            grid["local_gate"] = {k: sweep_gate(local, grid, k) for k in METHODS}
            heldout[syntax] = grid
        sites[str(layer)] = {
            "blocks_remaining": model.layers - layer,
            "independent_local_calibration": local,
            "heldout": heldout,
        }
    return {"protocol": "checkpoint-readout-transfer-v1", "checkpoint": CHECKPOINT,
            "revision": REVISION, "weights_sha256": WEIGHT_HASH,
            "vocab_sha256": VOCAB_HASH, "numpy": np.__version__, "scipy": scipy.__version__,
            "subjects": SUBJECTS, "pairs": PAIRS, "templates": TEMPLATES,
            "heldout_slots_per_site": len(TEMPLATES)*len(SUBJECTS)*len(PAIRS), "sites": sites}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration", type=Path, default=Path("results/fp16_readout_audit.json"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    old = args.calibration.read_bytes()
    if hashlib.sha256(old).hexdigest() != TINY_CAL_SHA:
        raise ValueError("expected the original, hash-pinned Tiny calibration report")
    result = evaluate(load_base(args.checkpoint), json.loads(old))
    result["tiny_calibration_sha256"] = hashlib.sha256(old).hexdigest()
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
