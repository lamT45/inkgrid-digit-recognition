"""Train a separate uppercase letter CNN on generated glyphs."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
import string
from pathlib import Path
import numpy as np
from train import forward

ROOT = Path(__file__).resolve().parent
LETTERS = string.ascii_uppercase


def main():
    rng = np.random.default_rng(42)
    data = np.load(ROOT / "letter_data.npz")
    x, y, xt, yt = (data[k] for k in ("x", "y", "xt", "yt"))
    w = {"kernel": rng.normal(0, .18, (8, 3, 3)).astype("float32"),
         "bias": np.zeros(8, "float32"),
         "dense": rng.normal(0, .05, (288, 26)).astype("float32"),
         "out_bias": np.zeros(26, "float32")}
    for epoch in range(25):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 64):
            idx = order[start:start+64]
            p, (patches, conv, flat) = forward(x[idx], w)
            delta = p.copy()
            delta[np.arange(len(idx)), y[idx]] -= 1
            delta /= len(idx)
            dconv = (delta @ w["dense"].T).reshape(conv.shape) * (conv > 0)
            grads = {"dense": flat.T @ delta, "out_bias": delta.sum(axis=0),
                     "kernel": np.einsum("bxyij,bxyf->fij", patches, dconv),
                     "bias": dconv.sum(axis=(0, 1, 2))}
            for key in w:
                w[key] -= (.035 if epoch < 16 else .012) * grads[key]
    p, _ = forward(xt, w)
    report = {"test_count": len(xt), "accuracy": float((p.argmax(axis=1) == yt).mean()),
              "data": "Synthetic uppercase glyphs with held-out font families"}
    (ROOT / "letters-model.json").write_text(json.dumps({k: v.tolist() for k, v in w.items()}, separators=(",", ":")))
    (ROOT / "letters-evaluation.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
