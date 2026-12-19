"""Frozen scalar polarity bridge in pinned BERT-Tiny and BERT-Base models."""
import argparse
import hashlib
import itertools
import json
import struct
from pathlib import Path

import numpy as np
from scipy.special import erf

MODELS = {
    "tiny": ("google/bert_uncased_L-2_H-128_A-2", "30b0a37ccaaa32f332884b96992754e246e48c5f", 2, 2),
    "base": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594", 12, 12),
}
VOCAB_SHA = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
BASE_SHA = "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3"
TINY_SHA = "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414"
FIT = (
    ("movie", "book", "game", "poem"),
    (("good", "bad"), ("nice", "awful"), ("easy", "difficult"),
     ("strong", "weak"), ("happy", "sad"), ("clean", "dirty")),
)
HELD = (
    ("journey", "lesson", "picture", "meal", "match", "garden"),
    (("safe", "dangerous"), ("calm", "angry"), ("bright", "dark"),
     ("pleasant", "unpleasant"), ("warm", "cold"), ("quiet", "loud")),
)
RIDGE = .1
SEED = 731
EDIT_POS = 4
MASK_POS = 8


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint(path):
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        if n > 1_000_000:
            raise ValueError("implausible safetensors header length")
        header = json.loads(f.read(n))
    buffer = np.memmap(path, mode="r", dtype=np.uint8, offset=8+n)
    weight = {}
    for key, spec in header.items():
        if key == "__metadata__":
            continue
        if spec["dtype"] != "F32":
            raise ValueError(f"expected FP32 at {key}")
        if key.endswith(".LayerNorm.gamma"):
            key = key.removesuffix(".gamma") + ".weight"
        elif key.endswith(".LayerNorm.beta"):
            key = key.removesuffix(".beta") + ".bias"
        first, last = spec["data_offsets"]
        weight[key] = buffer[first:last].view("<f4").reshape(spec["shape"])
    return weight


class Bert:
    def __init__(self, w, vocab, depth, heads):
        self.w, self.vocab, self.depth, self.heads = w, vocab, depth, heads

    def linear(self, x, stem):
        return x @ self.w[stem + ".weight"].T + self.w[stem + ".bias"]

    def norm(self, x, stem):
        d = x - x.mean(axis=-1, keepdims=True)
        return d / np.sqrt((d*d).mean(axis=-1, keepdims=True) + np.float32(1e-12)) * self.w[stem + ".weight"] + self.w[stem + ".bias"]

    @staticmethod
    def gelu(x):
        return x * np.float32(.5) * (np.float32(1.) + erf(x * np.float32(.7071067811865476)))

    def block(self, x, layer):
        stem = f"bert.encoder.layer.{layer}"
        b, t, d = x.shape
        h = self.heads
        vsize = d//h
        q, k, v = (self.linear(x, stem + ".attention.self." + p).reshape(b,t,h,vsize).transpose(0,2,1,3)
                   for p in ("query", "key", "value"))
        a = q @ k.swapaxes(-1,-2) / np.float32(np.sqrt(vsize))
        e = np.exp(a - a.max(axis=-1, keepdims=True))
        y = ((e/e.sum(axis=-1,keepdims=True)) @ v).transpose(0,2,1,3).reshape(b,t,d)
        y = self.norm(x + self.linear(y, stem + ".attention.output.dense"), stem + ".attention.output.LayerNorm")
        z = self.gelu(self.linear(y, stem + ".intermediate.dense"))
        return self.norm(y + self.linear(z, stem + ".output.dense"), stem + ".output.LayerNorm")

    def capture(self, rows):
        w = self.w
        ids = np.array([[self.vocab[t] for t in row] for row in rows])
        stem = "bert.embeddings."
        return self.block(self.norm(w[stem+"word_embeddings.weight"][ids] +
            w[stem+"position_embeddings.weight"][:ids.shape[1]] +
            w[stem+"token_type_embeddings.weight"][0], stem+"LayerNorm"), 0)

    def score(self, x):
        for layer in range(1,self.depth):
            x = self.block(x, layer)
        stem = "cls.predictions."
        x = self.norm(self.gelu(self.linear(x[:,MASK_POS], stem+"transform.dense")), stem+"transform.LayerNorm")
        weight = self.w.get(stem+"decoder.weight", self.w["bert.embeddings.word_embeddings.weight"])
        bias = self.w.get(stem+"bias")
        if bias is None:
            bias = self.w[stem+"decoder.bias"]
        return x @ weight.T + bias


def examples(split):
    rows, names, signs = [], [], []
    for subject, words in itertools.product(*split):
        for word, sign in zip(words, (1, -1)):
            rows.append(("[CLS]", "the", subject, "was", word, ".", "it", "was", "[MASK]", ".", "[SEP]"))
            names.append((subject, *words, word))
            signs.append(sign)
    return rows, names, np.asarray(signs)


def encoder(source, polarity):
    mean = source.mean(axis=0)
    x = source.astype(np.float64) - mean
    gram = x @ x.T
    penalty = RIDGE * max(float(np.trace(gram))/len(x), 1e-8)
    w = x.T @ np.linalg.solve(gram + penalty*np.eye(len(x)), polarity)
    return mean, w


def frozen_delta(z, arm):
    if arm == "shared":
        return -2*np.tanh(z)
    if arm == "linear":
        return -2*z
    raise ValueError(arm)


def interfaces(train, signs, arm):
    center, enc = encoder(train, signs)
    z = (train-center) @ enc
    change = frozen_delta(z, arm)
    donor_delta = train[np.arange(len(train)) ^ 1] - train
    dec = (change @ donor_delta) / max(float(change @ change), 1e-8)
    return center, enc, dec


def stats(logits, reference, baseline, ids):
    ix = np.arange(len(ids))
    margin = lambda scores: scores[ix,ids[:,0]] - scores[ix,ids[:,1]]
    now, orig, ref = map(margin, (logits, baseline, reference))
    flip = orig*now < 0
    expected = orig*ref < 0
    err = logits-reference
    drift = logits-baseline
    err[ix[:,None],ids] = 0
    drift[ix[:,None],ids] = 0
    scale = len(ids)*(logits.shape[1]-2)
    return {"case_count": len(ids), "reference_flips": int(expected.sum()),
            "eligible_flip_hits": int(np.count_nonzero(flip & expected)),
            "extra_flips": int(np.count_nonzero(flip & ~expected)),
            "effect_sign_matches": int(np.count_nonzero(np.sign(now-orig)==np.sign(ref-orig))),
            "target_effect_mae": float(np.abs(now-ref).mean()),
            "unrelated_logit_rms_vs_no_edit": float(np.sqrt(np.square(drift,dtype=np.float64).sum()/scale)),
            "unrelated_logit_rms_vs_donor": float(np.sqrt(np.square(err,dtype=np.float64).sum()/scale)),
            "margins": now.tolist()}


def run(model, batch=8):
    def collect(rows):
        return np.concatenate([model.capture(rows[i:i+batch]) for i in range(0,len(rows),batch)])
    def read(x):
        return np.concatenate([model.score(x[i:i+batch]) for i in range(0,len(x),batch)])
    train_rows, _, sign = examples(FIT)
    held_rows, names, _ = examples(HELD)
    train, held = collect(train_rows), collect(held_rows)
    ids = np.array([[model.vocab[a],model.vocab[b]] for _,a,b,_ in names])
    orig = read(held)
    native = held.copy()
    native[:,EDIT_POS] = held[np.arange(len(held))^1,EDIT_POS]
    donor = read(native)
    base = {"no_edit":stats(orig,donor,orig,ids), "fp32_donor":stats(donor,donor,orig,ids)}
    source = held[:,EDIT_POS]
    shuffle = np.random.default_rng(SEED).permutation(len(source))
    shared_edit_norm = None
    for label in ("shared", "linear"):
        mean, encode, decode = interfaces(train[:,EDIT_POS], sign, label)
        delta = frozen_delta((source-mean) @ encode, label)
        edits = [(label, delta)]
        if label == "shared":
            shared_edit_norm = np.abs(delta)*np.linalg.norm(decode)
            edits.append(("shuffled_state",delta[shuffle]))
        else:
            matched = np.sign(delta)*shared_edit_norm/max(np.linalg.norm(decode),1e-8)
            edits.append(("linear_norm_matched",matched))
        for name, values in edits:
            edited = held.copy()
            edited[:,EDIT_POS] += (values[:,None]*decode[None,:]).astype(np.float32)
            base[name] = stats(read(edited),donor,orig,ids)
    return {"fit": list(FIT), "held": list(HELD), "held_rows": names,
            "shared_module_parameters_fit": 0, "interface_map_coefficients_per_fitted_arm": 3*held.shape[-1],
            "edit_site": "adjective token after encoder block 1", "arms": base}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab", required=True, type=Path)
    p.add_argument("--tiny", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if set(FIT[0]) & set(HELD[0]) or {w for p in FIT[1] for w in p} & {w for p in HELD[1] for w in p}:
        p.error("fit/held subject or word overlap")
    if sha(args.vocab) != VOCAB_SHA:
        p.error("unexpected shared vocabulary hash")
    vocab = {token:i for i,token in enumerate(args.vocab.read_text().splitlines())}
    report = {"protocol":"mechanism-twins-frozen-polarity-bridge-v1", "numpy":np.__version__, "models":{}}
    for key in MODELS:
        path = getattr(args,key)
        if path is None:
            continue
        model, rev, depth, heads = MODELS[key]
        digest = sha(path)
        if digest != {"tiny": TINY_SHA, "base": BASE_SHA}[key]:
            p.error(f"unexpected {key} weight hash")
        print("running",model,flush=True)
        report["models"][key] = {"model":model,"revision":rev,"weights_sha256":digest,
                                 **run(Bert(checkpoint(path),vocab,depth,heads))}
    if not report["models"]:
        p.error("provide --tiny and/or --base")
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
