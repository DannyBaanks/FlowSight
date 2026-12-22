"""Fit verify-1 heads: one L2 logistic regression per class on crop+context vectors.

Usage:
  verify_train.py --data A.npz B.npz --check          # train on A, test on B and back
  verify_train.py --data A.npz B.npz --out W.json --l2 L
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import flowsight_verify as verify

L2S = (1e-6, 1e-5, 3e-5)


def load(paths):
    parts = [np.load(p) for p in paths]
    return {k: np.concatenate([d[k] for d in parts]) for k in ("x", "y", "label", "kind", "id")}


def fit(x, y, l2):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    pos = max(1.0, y.sum())
    neg = max(1.0, len(y) - y.sum())
    w = np.where(y == 1, 0.5 / pos, 0.5 / neg)

    def loss(theta):
        beta, b = theta[:-1], theta[-1]
        z = x @ beta + b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        value = -(w * (y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))).sum() + l2 * beta @ beta
        g = w * (p - y)
        return value, np.concatenate([x.T @ g + 2 * l2 * beta, [g.sum()]])

    res = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "gtol": 1e-9})
    return res.x[:-1], float(res.x[-1])


def auc(s, y):
    y = y.astype(bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def train(d, l2):
    heads = {}
    for label in sorted(set(d["label"])):
        m = d["label"] == label
        heads[label] = fit(d["x"][m], d["y"][m], l2)
    return heads


def score(heads, d):
    s = np.full(len(d["y"]), np.nan)
    for label, (beta, b) in heads.items():
        m = d["label"] == label
        s[m] = d["x"][m].astype(np.float64) @ beta + b
    return s


def check(a, b):
    for l2 in L2S:
        out = {}
        for name, (tr, te) in {"a->b": (a, b), "b->a": (b, a)}.items():
            s = score(train(tr, l2), te)
            out[name] = {"auc": round(auc(s, te["y"]), 4)}
            for kind in ("part", "shift", "enlarged", "merge", "background"):
                m = (te["kind"] == kind) | (te["y"] == 1)
                out[name][kind] = round(auc(s[m], te["y"][m]), 4)
        print(json.dumps({"l2": l2, **out}), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs=2, required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--l2", type=float)
    args = parser.parse_args()
    a, b = load([args.data[0]]), load([args.data[1]])
    if args.check:
        check(a, b)
    else:
        d = {k: np.concatenate([a[k], b[k]]) for k in a}
        heads = train(d, args.l2)
        data = {
            "version": verify.VERSION,
            "context": verify.CONTEXT,
            "l2": args.l2,
            "samples": {k: int((d["label"] == k).sum()) for k in heads},
            "heads": {k: {"weight": np.round(beta, 7).tolist(), "bias": round(b, 7)} for k, (beta, b) in heads.items()},
        }
        with args.out.open("x") as fp:
            json.dump(data, fp, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
