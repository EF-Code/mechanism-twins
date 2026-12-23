"""Observe storage/accumulation measurement floors on a frozen trained MNIST MLP.

Only the checkpoint's known dense/ReLU operations are reimplemented. No remote
Python code, pickle, training, or model modification is used.
"""
import argparse
import gzip
import hashlib
import json
import struct
import urllib.request

import numpy as np

REVISION = "7ed1e96d182395fd7380ea8495b9eb2364ce9dc1"
MODEL = f"https://huggingface.co/dacorvo/mnist-mlp/resolve/{REVISION}/model.safetensors"
DATA = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "model": (MODEL, "59dfd2968fc0c60192c8e41ecff29f9271ec625684c9c3368ceae4166d089aec"),
    "images": (DATA + "t10k-images-idx3-ubyte.gz", "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"),
    "labels": (DATA + "t10k-labels-idx1-ubyte.gz", "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"),
}
LAYERS = (("input_layer", 784, 256), ("mid_layer", 256, 256), ("output_layer", 256, 10))
REGIMES = (("float64", "float64"), ("float32", "float64"), ("float32", "float32"),
           ("float16", "float64"), ("float16", "float32"))
SPLIT_SEED = 8345
PER_SPLIT = 256
DOSES = (0.00001, 0.0001, 0.001, 0.01, 0.1)
TOLERANCE = 1e-6


def fetch(key):
    url, digest = FILES[key]
    with urllib.request.urlopen(url, timeout=60) as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{key} checksum mismatch")
    return data


def load_weights(blob):
    """Strict loader for these six pinned F32 tensors only."""
    size, = struct.unpack_from("<Q", blob)
    if not 0 < size <= 65536 or len(blob) < 8 + size:
        raise ValueError("invalid header length")
    header = json.loads(blob[8:8 + size])
    body = memoryview(blob)[8 + size:]
    weights = {}
    intervals = []
    for layer, m, n in LAYERS:
        for suffix, shape in (("weight", (n, m)), ("bias", (n,))):
            key = layer + "." + suffix
            item = header[key]
            start, end = item["data_offsets"]
            if (item["dtype"] != "F32" or tuple(item["shape"]) != shape
                    or not 0 <= start <= end <= len(body)
                    or end - start != 4 * int(np.prod(shape))):
                raise ValueError(f"unexpected tensor layout: {key}")
            v = np.frombuffer(body[start:end], dtype="<f4").reshape(shape)
            if not np.isfinite(v).all():
                raise ValueError(f"nonfinite tensor: {key}")
            weights[key] = v
            intervals.append((start, end))
    if set(header) - {"__metadata__"} != set(weights):
        raise ValueError("unexpected extra tensors")
    ordered = sorted(intervals)
    if ordered[0][0] != 0 or ordered[-1][1] != len(body) or any(
            a[1] != b[0] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("noncontiguous payload")
    return weights


def load_mnist(image_blob, label_blob):
    image, label = gzip.decompress(image_blob), gzip.decompress(label_blob)
    magic, count, h, w = struct.unpack_from(">IIII", image)
    lmagic, lcount = struct.unpack_from(">II", label)
    if (magic, count, h, w, lmagic, lcount) != (2051, 10000, 28, 28, 2049, 10000):
        raise ValueError("unexpected IDX headers")
    if len(image) != 16 + count * h * w or len(label) != 8 + count:
        raise ValueError("unexpected IDX sizes")
    x = np.frombuffer(image, dtype=np.uint8, offset=16).reshape(count, h * w)
    y = np.frombuffer(label, dtype=np.uint8, offset=8)
    if np.max(y) > 9:
        raise ValueError("invalid label")
    return x, y


def forward(raw, weights, storage, accumulator, darkening=0.):
    """Published normalization; logits before the model's final softmax.

    Hidden activations and parameters are rounded to storage dtype, then
    converted to compute dtype for matrix product and bias add. NumPy float32
    matmul may use an implementation-specific reduction order; no claim of
    native GPU or true half-precision accumulation is made.
    """
    x = ((raw.astype(np.float64) / 255. * (1. - darkening)) - .1307) / .3081
    for i, (layer, _, _) in enumerate(LAYERS):
        w = weights[layer + ".weight"].astype(storage).astype(accumulator)
        b = weights[layer + ".bias"].astype(storage).astype(accumulator)
        x = x.astype(storage).astype(accumulator) @ w.T + b
        if i < len(LAYERS) - 1:
            x = np.maximum(x, 0)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite logits")
    return x.astype(np.float64)


def margin(logits, labels):
    target = logits[np.arange(len(labels)), labels]
    return target - (logits.sum(axis=1) - target) / 9


def classify(measured, truth, threshold):
    """Known benign reference contrasts, excluding numerical zero reference."""
    eligible = np.abs(truth) > 1e-12
    called = np.abs(measured) > threshold
    correct = np.sign(measured) == np.sign(truth)
    return {
        "eligible": int(eligible.sum()),
        "correct_sign_detected": int((eligible & called & correct).sum()),
        "wrong_sign_detected": int((eligible & called & ~correct).sum()),
        "reference_zero_false_calls": int((~eligible & called).sum()),
    }


def evaluate(weights, images, labels, count=PER_SPLIT):
    if not 1 <= count <= len(images) // 2:
        raise ValueError("invalid split size")
    sample = np.random.default_rng(SPLIT_SEED).permutation(len(images))[:2*count]
    cal_ix, held_ix = np.split(sample, 2)
    assert not (set(cal_ix) & set(held_ix))
    cal, held = images[cal_ix], images[held_ix]
    yc, yh = labels[cal_ix], labels[held_ix]
    ref_cal = forward(cal, weights, "float64", "float64")
    ref_held = forward(held, weights, "float64", "float64")
    rc, rh = margin(ref_cal, yc), margin(ref_held, yh)
    ref_deltas = {d: margin(forward(held, weights, "float64", "float64", d), yh) - rh
                  for d in DOSES}
    rows = []
    for storage, accumulator in REGIMES:
        before = forward(held, weights, storage, accumulator)
        repeat = forward(held, weights, storage, accumulator)
        same_batch_repeat_max = float(np.max(np.abs(before - repeat)))
        # Same exact input, distinct matrix shapes. Separate from cross-dtype sham.
        singleton = np.concatenate([forward(held[i:i+1], weights, storage, accumulator)
                                    for i in range(min(16, count))])
        singleton_max = float(np.max(np.abs(before[:len(singleton)] - singleton)))
        bc, bh = margin(forward(cal, weights, storage, accumulator), yc), margin(before, yh)
        null_cal, null_held = bc - rc, bh - rh
        threshold = max(TOLERANCE, float(np.max(np.abs(null_cal))))
        contrasts = []
        for dose, truth in ref_deltas.items():
            variant = margin(forward(held, weights, storage, accumulator, dose), yh)
            cross = variant - rh
            paired = variant - bh
            contrasts.append({
                "darkening_fraction": dose,
                "reference_mean_abs_effect": float(np.mean(np.abs(truth))),
                "cross_regime_mae": float(np.mean(np.abs(cross - truth))),
                "within_regime_paired_mae": float(np.mean(np.abs(paired - truth))),
                "fixed": classify(cross, truth, TOLERANCE),
                "calibrated": classify(cross, truth, threshold),
            })
        rows.append({
            "storage": storage, "accumulator": accumulator,
            "calibration_threshold": threshold,
            "held_sham_count": count,
            "held_sham_max_abs": float(np.max(np.abs(null_held))),
            "held_sham_mean_abs": float(np.mean(np.abs(null_held))),
            "held_sham_fixed_false_calls": int((np.abs(null_held) > TOLERANCE).sum()),
            "held_sham_calibrated_false_calls": int((np.abs(null_held) > threshold).sum()),
            "same_batch_repeat_max_logit_difference": same_batch_repeat_max,
            "singleton_vs_batch_max_logit_difference": singleton_max,
            "held_correct": int((before.argmax(axis=1) == yh).sum()),
            "held_label_disagreements_vs_reference": int((before.argmax(axis=1) != ref_held.argmax(axis=1)).sum()),
            "contrasts": contrasts,
        })
    return {
        "protocol": "mechanism-twins-frozen-mnist-floor-v1",
        "checkpoint": "dacorvo/mnist-mlp@" + REVISION,
        "file_sha256": {name: digest for name, (_, digest) in FILES.items()},
        "numpy": np.__version__, "split_seed": SPLIT_SEED,
        "calibration_indices": cal_ix.tolist(), "held_indices": held_ix.tolist(),
        "fixed_threshold": TOLERANCE,
        "reference_held_correct": int((ref_held.argmax(axis=1) == yh).sum()),
        "rows": rows,
    }


def self_test():
    actual = classify(np.array([.2, -.3, .01, .3]), np.array([.3, .2, 0., 0.]), .1)
    assert actual == {"eligible": 2, "correct_sign_detected": 1, "wrong_sign_detected": 1,
                      "reference_zero_false_calls": 1}
    logits = np.arange(20, dtype=float).reshape(2, 10)
    np.testing.assert_allclose(margin(logits, np.array([0, 9])), [-5, 5])
    # Sparse manually calculable network: first input passes via two hidden ReLUs.
    weights = {}
    for layer, m, n in LAYERS:
        weights[layer + ".weight"] = np.zeros((n, m), dtype=np.float32)
        weights[layer + ".bias"] = np.zeros(n, dtype=np.float32)
        weights[layer + ".weight"][0, 0] = 1.
    x = np.zeros((2, 784), dtype=np.uint8)
    x[0, 0] = 255
    out = forward(x, weights, "float64", "float64")
    assert out[0, 0] == (1. - .1307) / .3081
    assert out[1, 0] == 0 and not np.any(out[:, 1:])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--verify-repeat", action="store_true")
    args = p.parse_args()
    self_test()
    if args.self_test:
        print("frozen MNIST measurement controls passed")
        return
    w = load_weights(fetch("model"))
    x, y = load_mnist(fetch("images"), fetch("labels"))
    result = evaluate(w, x, y)
    if result["reference_held_correct"] < .9 * PER_SPLIT:
        raise ValueError("checkpoint task accuracy below sanity gate")
    if args.verify_repeat and result != evaluate(w, x, y):
        raise ValueError("full repeated evaluation differed")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
