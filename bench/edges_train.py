"""Fit edges-1 on historical move descriptors and pick its threshold by grouped CV.

Usage: edges_train.py DEV.jsonl OUT.json [--threshold T]
Without --threshold, prints cross-validated hits gained and lost per threshold.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import flowsight_edges as edges
from flowsight_relations import iou

GAIN = 0.02
L2 = 0.05
THRESHOLDS = (-2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.5)


def load(path):
    return [json.loads(line) for line in Path(path).open()]


def fit(photos):
    x = edges.expand(np.concatenate([np.asarray(p["x"]) for p in photos]))
    y = np.concatenate([np.asarray(p["iou"]) - p["iou0"] > GAIN for p in photos])
    w = np.concatenate([np.full(len(p["x"]), 1 / len(p["x"])) for p in photos])
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    bias = [len(edges.FIELDS) - 1, 2 * len(edges.FIELDS) - 1]
    mean[bias] = 0.0  # keep both bias columns (grow and shrink)
    scale[bias] = 1.0
    scale[scale < 1e-9] = 1.0
    z = (x - mean) / scale
    beta = np.zeros(z.shape[1])
    w = w / w.sum()
    for _ in range(300):  # Newton steps on weighted logistic loss with L2
        p = 1 / (1 + np.exp(-(z @ beta)))
        grad = z.T @ (w * (p - y)) + L2 * beta / len(photos)
        hess = (z * (w * p * (1 - p))[:, None]).T @ z + L2 * np.eye(len(beta)) / len(photos)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-10:
            break
    return mean, scale, beta


def outcome(p, params, threshold, single=False):
    moves = [tuple(m) for m in p["moves"]]
    s = edges.scores(np.asarray(p["x"]), (*params, threshold))
    new, used = edges.combine(p["box"], p["size"], moves, s, threshold, single)
    after = max(iou(new, g) for g in p["boxes"])
    return p["iou0"] >= 0.5, after >= 0.5, bool(used), after - p["iou0"]


def evaluate(photos, folds=5, single=False):
    rows = {t: [] for t in THRESHOLDS}
    order = sorted(photos, key=lambda p: p["id"])
    for k in range(folds):
        train = [p for i, p in enumerate(order) if i % folds != k]
        test = [p for i, p in enumerate(order) if i % folds == k]
        params = fit(train)
        for t in THRESHOLDS:
            rows[t].extend(outcome(p, params, t, single) for p in test)
    for t, r in rows.items():
        before = sum(a for a, *_ in r)
        after = sum(b for _, b, *_ in r)
        gains = sum(b and not a for a, b, *_ in r)
        losses = sum(a and not b for a, b, *_ in r)
        changed = sum(c for *_, c, _ in r)
        mean = float(np.mean([d for *_, d in r]))
        print(json.dumps({"single": single, "threshold": t, "photos": len(r), "before": before, "after": after,
                          "gains": gains, "losses": losses, "changed": changed,
                          "mean_iou_change": round(mean, 4)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    photos = load(args.dev)
    if args.threshold is None:
        evaluate(photos)
        evaluate(photos, single=True)
    else:
        mean, scale, beta = fit(photos)
        data = {
            "version": edges.VERSION,
            "features": list(edges.FIELDS),
            "mean": np.round(mean, 8).tolist(),
            "scale": np.round(scale, 8).tolist(),
            "weight": np.round(beta, 8).tolist(),
            "threshold": args.threshold,
            "single": args.single,
            "steps": list(edges.STEPS),
            "photos": len(photos),
            "gain": GAIN,
            "l2": L2,
        }
        with args.out.open("x") as fp:
            json.dump(data, fp, sort_keys=True, separators=(",", ":"))
