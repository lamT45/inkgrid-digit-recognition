"""Train a compact convolutional neural network on UCI Optdigits."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import json
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent


def load(name):
    data = np.loadtxt(ROOT / name, delimiter=",")
    return data[:, :64].reshape(-1, 8, 8).astype("float32") / 16, data[:, 64].astype(int)


def forward(x, w):
    patches = sliding_window_view(x, (3, 3), axis=(1, 2))
    conv = np.einsum("bxyij,fij->bxyf", patches, w["kernel"]) + w["bias"]
    active = np.maximum(conv, 0)
    flat = active.reshape(len(x), -1)
    logits = flat @ w["dense"] + w["out_bias"]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True), (patches, conv, flat)


def main():
    rng = np.random.default_rng(42)
    x, y = load("optdigits.tra")
    xt, yt = load("optdigits.tes")
    w = {
        "kernel": rng.normal(0, .18, (8, 3, 3)).astype("float32"),
        "bias": np.zeros(8, "float32"),
        "dense": rng.normal(0, .05, (288, 10)).astype("float32"),
        "out_bias": np.zeros(10, "float32"),
    }
    for epoch in range(25):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 64):
            idx = order[start:start+64]
            p, (patches, conv, flat) = forward(x[idx], w)
            delta = p.copy()
            delta[np.arange(len(idx)), y[idx]] -= 1
            delta /= len(idx)
            dflat = delta @ w["dense"].T
            dconv = dflat.reshape(conv.shape) * (conv > 0)
            grads = {
                "dense": flat.T @ delta,
                "out_bias": delta.sum(axis=0),
                "kernel": np.einsum("bxyij,bxyf->fij", patches, dconv),
                "bias": dconv.sum(axis=(0, 1, 2)),
            }
            rate = .035 if epoch < 16 else .012
            for key in w:
                w[key] -= rate * grads[key]
    probs, _ = forward(xt, w)
    pred = probs.argmax(axis=1)
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (yt, pred), 1)
    report = {"train_count": len(x), "test_count": len(xt),
              "accuracy": float((pred == yt).mean()), "confusion_matrix": matrix.tolist()}
    (ROOT / "evaluation.json").write_text(json.dumps(report, indent=2))
    (ROOT / "model.json").write_text(json.dumps({k: v.tolist() for k, v in w.items()}, separators=(",", ":")))
    examples = [{"label": int(yt[i]), "pixels": (xt[i]*16).astype(int).flatten().tolist()}
                for i in [int(np.flatnonzero(yt == digit)[0]) for digit in range(10)]]
    (ROOT / "examples.json").write_text(json.dumps(examples))
    print(report["accuracy"])


if __name__ == "__main__":
    main()
