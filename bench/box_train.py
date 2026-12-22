"""Train a small contextual box classifier on recorded candidate evidence only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import flowsight_box_encoder as enc
from flowsight_relations import iou

PANELS = ("fresh", "reserve2", "new")
SEED = 1220


def dataset(root):
    groups = []
    seen = set()
    hashes = {}
    for panel in PANELS:
        path = root / panel
        raw = (path / "raw.jsonl").read_bytes()
        hashes[panel] = hashlib.sha256(raw).hexdigest()
        report = json.loads((path / "report.json").read_bytes())
        if hashes[panel] != report["raw"] or len(raw.splitlines()) != 100:
            raise ValueError("invalid training panel")
        for line in raw.splitlines():
            entry = json.loads(line)
            p = entry["photo"]
            ids = (p["id"], entry["decoded"], entry["sha256"])
            if seen.intersection(ids):
                raise ValueError("duplicate training photo")
            seen.update(ids)
            result = entry["result"]
            if result["recurrent"]["version"] != "recurrent-3":
                raise ValueError("different proposal policy")
            rows = enc.candidates(result)
            # COCO annotations here cover one target class. Avoid treating an
            # unannotated object of a different class as a localization failure.
            if len(rows) < 2 or result["hits"][0]["label"] != p["label"]:
                continue
            boxes = [r[2] for r in rows]
            old = boxes.index(result["hits"][0]["box"])
            x = enc.features(rows, p["size"])
            y = np.array([max(iou(b, ref) for ref in p["boxes"]) for b in boxes])
            groups.append((x, y, old, entry["decoded"]))
    return groups, hashes


def fit(groups, penalty=0.002, linear=False):
    """Full-batch cross entropy with soft IoU targets and photo-balanced weights."""
    x = np.vstack([g[0] for g in groups])
    y = np.concatenate([g[1] for g in groups])
    target = 0.65 * (y >= 0.5) + 0.35 * y
    weights = np.concatenate([np.full(len(g[1]), 1 / len(g[1])) for g in groups])
    weights *= 1 + 2 * (y >= 0.5)
    weights /= weights.sum()
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.001)
    z = np.clip((x - mean) / scale, -4, 4)
    n = z.shape[1]
    h = enc.HIDDEN

    def split(theta):
        return (
            theta[: n * h].reshape(n, h),
            theta[n * h : n * h + h],
            theta[-h - 1 : -1],
            theta[-1:],
        )

    def cost(theta):
        if linear:
            scores = z @ theta[:-1] + theta[-1]
        else:
            w, b, v, c = split(theta)
            hidden = np.tanh(z @ w + b)
            scores = hidden @ v + c
        loss = weights @ (np.logaddexp(0, scores) - target * scores)
        ds = (expit(scores) - target) * weights
        if linear:
            gradient = np.r_[z.T @ ds, ds.sum()]
        else:
            delta = ds[:, None] * v * (1 - hidden**2)
            gradient = np.r_[
                (z.T @ delta).ravel(), delta.sum(axis=0), hidden.T @ ds, ds.sum()
            ]
        return loss + 0.5 * penalty * (theta @ theta), gradient + penalty * theta

    rng = np.random.default_rng(SEED)
    start = np.zeros(n + 1) if linear else rng.normal(0, 0.1, n * h + 2 * h + 1)
    opt = minimize(
        cost,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2400, "gtol": 1e-6},
    )
    if not opt.success or not np.isfinite(opt.fun):
        raise ValueError(str(opt.message))
    return (mean, scale, opt.x) if linear else (mean, scale, *split(opt.x))


def evaluate(groups, penalty, linear=False):
    folds = np.array([int(g[3][:8], 16) % 5 for g in groups])
    outputs = []
    for fold in range(5):
        params = fit([g for k, g in zip(folds, groups) if k != fold], penalty, linear)
        for k, (x, y, old, _) in zip(folds, groups):
            if k != fold:
                continue
            if linear:
                mu, std, theta = params
                scores = np.clip((x - mu) / std, -4, 4) @ theta[:-1] + theta[-1]
            else:
                scores = enc.logits(x, params)
            outputs.append((scores, y, old, x))
    for margin in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        totals = np.zeros(5, dtype=int)
        for scores, y, old, x in outputs:
            pick, _ = enc.select(scores, old, margin)
            before, after = y[old] >= 0.5, y[pick] >= 0.5
            totals += [
                before,
                after,
                not before and after,
                before and not after,
                pick != old,
            ]
        print(
            "linear" if linear else "encoder",
            penalty,
            margin,
            totals.tolist(),
            flush=True,
        )

    return outputs


def calibrate(outputs):
    cells = [[0, 0, 0] for _ in range(6)]
    for scores, y, old, x in outputs:
        pick, _ = enc.select(scores, old, 0)
        if pick == old:
            continue
        counts = cells[enc.cell(x, scores, old, pick)]
        counts[0] += 1
        counts[1] += int(y[old] < 0.5 <= y[pick])
        counts[2] += int(y[pick] < 0.5 <= y[old])
    return cells


def train(root, out):
    groups, hashes = dataset(root)
    print(
        "photos, boxes, positives",
        len(groups),
        sum(len(g[1]) for g in groups),
        sum(int((g[1] >= 0.5).sum()) for g in groups),
        flush=True,
    )
    print("out of fold: method penalty margin [before, after, gained, lost, swaps]")
    evaluate(groups, 0.002, True)
    calibration = calibrate(evaluate(groups, 0.002))
    print("calibration", calibration)
    params = fit(groups)
    obj = {
        "version": enc.VERSION,
        "features": list(enc.FIELDS),
        "sources": hashes,
        "seed": SEED,
        "calibration": calibration,
        **{
            name: arr.tolist()
            for name, arr in zip(
                ("mean", "scale", "weight", "bias", "head", "offset"),
                params,
                strict=True,
            )
        },
    }
    enc.unpack(obj)
    with out.open("x") as fp:
        json.dump(obj, fp, sort_keys=True, allow_nan=False)
        fp.write("\n")
    print(hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    train(args.root, args.out)
