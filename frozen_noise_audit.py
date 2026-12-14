"""Fixed-budget BERT-Tiny patch repeatability and storage-precision audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.special import erf

MODEL = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
WEIGHT_HASH = "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414"
VOCAB_HASH = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
WORDS = (("good", "bad"), ("fortunate", "unfortunate"), ("solid", "weak"),
         ("nice", "awful"), ("safe", "dangerous"), ("kind", "cruel"),
         ("fair", "unfair"), ("positive", "negative"))
SUBJECTS = ("movie", "story", "book", "game")
MODES = ("fp32", "fp16", "bf16")


def load_checkpoint(weights, vocab):
    for path, expected in ((weights, WEIGHT_HASH), (vocab, VOCAB_HASH)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"unexpected SHA-256 for {path.name}")
    with weights.open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        data = f.read()
    parsed = {}
    for key, spec in header.items():
        if key == "__metadata__":
            continue
        if spec["dtype"] != "F32":
            raise ValueError("expected fp32 checkpoint")
        begin, end = spec["data_offsets"]
        parsed[key] = np.frombuffer(data[begin:end], dtype="<f4").reshape(spec["shape"])
    return parsed, {token: i for i, token in enumerate(vocab.read_text().splitlines())}


class FrozenBert:
    def __init__(self, weights, vocab, *, layers=2, heads=2, layer_norm_eps=1e-12):
        self.w, self.vocab = weights, vocab
        self.layers, self.heads = layers, heads
        self.width = weights["bert.embeddings.word_embeddings.weight"].shape[-1]
        if layers < 2 or heads < 1 or self.width % heads:
            raise ValueError("unsupported BERT geometry")
        self.head_width = self.width // heads
        self.norm_eps = np.float32(layer_norm_eps)

    def linear(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def norm(self, x, name):
        xc = x - x.mean(axis=-1, keepdims=True)
        z = xc / np.sqrt((xc * xc).mean(axis=-1, keepdims=True) + self.norm_eps)
        return z * self.w[name + ".weight"] + self.w[name + ".bias"]

    @staticmethod
    def gelu(x):
        return x * np.float32(.5) * (np.float32(1.) + erf(x * np.float32(.7071067811865476)))

    def block(self, x, layer):
        name = f"bert.encoder.layer.{layer}"
        heads = lambda name_: self.linear(x, name + ".attention.self." + name_).reshape(
            len(x), self.heads, self.head_width).transpose(1, 0, 2)
        q, k, v = (heads(p) for p in ("query", "key", "value"))
        a = q @ k.transpose(0, 2, 1) / np.float32(np.sqrt(self.head_width))
        exp = np.exp(a - a.max(axis=-1, keepdims=True))
        y = ((exp / exp.sum(axis=-1, keepdims=True)) @ v).transpose(1, 0, 2).reshape(len(x), self.width)
        y = self.norm(x + self.linear(y, name + ".attention.output.dense"),
                      name + ".attention.output.LayerNorm")
        z = self.gelu(self.linear(y, name + ".intermediate.dense"))
        return self.norm(y + self.linear(z, name + ".output.dense"), name + ".output.LayerNorm")

    def capture(self, tokens, *, through=1):
        if not 0 < through < self.layers:
            raise ValueError("patch site must have a downstream encoder block")
        ids = [self.vocab[t] for t in tokens]
        w = self.w
        x = (w["bert.embeddings.word_embeddings.weight"][ids] +
             w["bert.embeddings.position_embeddings.weight"][:len(ids)] +
             w["bert.embeddings.token_type_embeddings.weight"][0])
        x = self.norm(x, "bert.embeddings.LayerNorm")
        for layer in range(through):
            x = self.block(x, layer)
        return x

    def logits(self, captured, mask_pos, output_tokens, *, after=1):
        """Read raw FP32 logits in the requested token order."""
        if not 0 < after < self.layers:
            raise ValueError("patch site must have a downstream encoder block")
        hidden = captured
        for layer in range(after, self.layers):
            hidden = self.block(hidden, layer)
        mask = hidden[mask_pos]
        transformed = self.norm(self.gelu(self.linear(mask, "cls.predictions.transform.dense")),
                                "cls.predictions.transform.LayerNorm")
        ids = [self.vocab[t] for t in output_tokens]
        decoder = self.w.get("cls.predictions.decoder.weight",
                             self.w["bert.embeddings.word_embeddings.weight"])
        logits = decoder[ids] @ transformed
        bias = self.w.get("cls.predictions.bias")
        if bias is None:
            bias = self.w["cls.predictions.decoder.bias"]
        logits += bias[ids]
        return logits

    def readout(self, captured, mask_pos, output_tokens):
        logits = self.logits(captured, mask_pos, output_tokens)
        return float(logits[0] - logits[1])


def roundtrip(x, mode):
    """Lossy storage only; resumed transformer arithmetic is unchanged FP32."""
    if mode == "fp32":
        return x.copy()
    if mode == "fp16":
        return x.astype(np.float16).astype(np.float32)
    if mode == "bf16":
        bits = x.astype(np.float32, copy=True).view(np.uint32)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)
    raise ValueError(mode)


def probe(model, subject, adjectives, mode):
    positive, negative = adjectives
    def tokens(noun, word):
        return ("[CLS]", "the", noun, "was", word, ".", "it", "was", "[MASK]", ".", "[SEP]")
    recipient = model.capture(tokens(subject, positive))
    sham_subject = SUBJECTS[(SUBJECTS.index(subject) + 1) % len(SUBJECTS)]
    same_token = model.capture(tokens(sham_subject, positive))
    live = model.capture(tokens(subject, negative))
    read = lambda x: model.readout(x, 8, (positive, negative))
    # Store recipient and donor by the same route. This makes identity a
    # meaningful negative control for cancellation, not a model of live error.
    stored = roundtrip(recipient, mode)
    base = read(stored)
    effects = []
    for donor in (recipient, same_token, live):
        patched = stored.copy()
        patched[4] = roundtrip(donor[4], mode)
        effects.append(read(patched) - base)
    return effects


def report(model, repeats):
    if repeats < 2:
        raise ValueError("require at least two full repeats")
    probes = [(subject, pair) for subject in SUBJECTS for pair in WORDS]
    labels = ("identity", "same_token_context", "live")
    runs = np.asarray([[[
        probe(model, subject, pair, mode) for subject, pair in probes]
        for mode in MODES] for _ in range(repeats)])
    error = runs[0, 1:, :, :] - runs[0, 0, :, :]
    # Pair by subject/word cell; intervals describe this fixed set of probes,
    # not generalization over prompts, networks, or storage backends.
    bootstrap = np.random.default_rng(278).integers(len(probes), size=(4000, len(probes)))
    def rms(x, axis=0):
        return np.sqrt(np.mean(np.square(x), axis=axis))
    effects = runs[0, 0]
    contrasts = {}
    for i, mode in enumerate(MODES[1:]):
        sample = error[i]
        diff = rms(sample[bootstrap, 2], 1) - rms(sample[bootstrap, 1], 1)
        contrasts[mode] = {
            "rms_error_vs_fp32": dict(zip(labels, rms(sample).tolist())),
            "mean_signed_error_vs_fp32": dict(zip(labels, sample.mean(0).tolist())),
            "live_minus_context_error_rms": float(rms(sample[:, 2])-rms(sample[:, 1])),
            "paired_probe_bootstrap_95pct": np.quantile(diff, [.025, .975]).tolist(),
            "errors_by_probe": sample.tolist(),
        }
    return {"protocol": "frozen-bert-sham-noise-audit-v1", "model": MODEL,
            "revision": REVISION, "weights_sha256": WEIGHT_HASH, "vocab_sha256": VOCAB_HASH,
            "runtime": "CPU NumPy/SciPy forward, eval semantics, no dropout, FP32 arithmetic",
            "numpy": np.__version__, "identifying_patches": len(probes), "full_repeats": repeats,
            "conditions": list(MODES), "probe_order": probes, "effect_order": labels,
            "max_abs_within_setting_repeat_difference": dict(zip(
                MODES, np.abs(runs - runs[:1]).max(axis=(0, 2, 3)).tolist())),
            "fp32_effect_rms": dict(zip(labels, rms(effects).tolist())),
            "fp32_effects_by_probe": effects.tolist(), "storage_contrasts": contrasts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--vocab", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=8)
    args = p.parse_args()
    result = report(FrozenBert(*load_checkpoint(args.weights, args.vocab)), args.repeats)
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("fp32_effect_rms",
          "max_abs_within_setting_repeat_difference")}, indent=2))


if __name__ == "__main__":
    main()
