"""Fit a class-conditioned pairwise ranker using verified Recurrent-3 traces."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import flowsight_box_encoder as enc
import flowsight_pairwise as rank
from flowsight_relations import iou


def dataset(recurrent, hypotheses):
    panels = [
        recurrent / "fresh",
        recurrent / "reserve2",
        recurrent / "new",
        hypotheses / "2",
        hypotheses / "complete3",
    ]
    seen, groups, sources = set(), [], {}
    for k, folder in enumerate(panels):
        raw = (folder / "raw.jsonl").read_bytes()
        fingerprint = hashlib.sha256(raw).hexdigest()
        if (
            len(raw.splitlines()) != 100
            or fingerprint != json.loads((folder / "report.json").read_bytes())["raw"]
        ):
            raise ValueError("invalid panel")
        sources[folder.name] = fingerprint
        for entry in map(json.loads, raw.splitlines()):
            p = entry["photo"]
            keys = (p["id"], entry["decoded"], entry["sha256"])
            if seen.intersection(keys):
                raise ValueError("duplicate photo")
            seen.update(keys)
            result = entry["result" if k < 3 else "base"]
            if result["recurrent"]["version"] != "recurrent-3":
                raise ValueError("unexpected policy")
            rows = enc.candidates(result)
            if len(rows) < 2 or result["hits"][0]["label"] != p["label"]:
                continue
            hit = result["hits"][0]
            old = [(r[2], r[4]["id"]) for r in rows].index((hit["box"], hit["id"]))
            x = enc.features(rows, p["size"])
            good = np.array(
                [any(iou(r[2], b) >= 0.5 for b in p["boxes"]) for r in rows]
            )
            groups.append((k, x, good, old, hit["label"]))
    return groups, sources


def fit(groups):
    labels = sorted({g[-1] for g in groups})
    xs = [rank.expand(x, label, labels) for _, x, _, _, label in groups]
    all_x = np.vstack(xs)
    mean = all_x.mean(0)
    scale = all_x.std(0).clip(0.001)
    pairs, weights = [], []
    for x, (_, _, good, _, _) in zip(xs, groups, strict=True):
        pos, neg = np.where(good[:, None] & ~good[None, :])
        if not len(pos):
            continue
        z = np.clip((x - mean) / scale, -4, 4)
        pairs.append(z[pos] - z[neg])
        # Each informative photo has the same total weight.
        weights.append(np.full(len(pos), 1 / len(pos)))
    if not pairs:
        raise ValueError("no informative pairs")
    diff = np.vstack(pairs)
    w = np.concatenate(weights) / len(pairs)

    def cost(theta):
        s = -(diff @ theta)
        loss = w @ np.logaddexp(0, s) + 0.025 * (theta @ theta)
        return loss, 0.05 * theta - diff.T @ (w * expit(s))

    opt = minimize(cost, np.zeros(len(mean)), jac=True, method="L-BFGS-B")
    if not opt.success or not np.isfinite(opt.fun):
        raise ValueError(str(opt.message))
    return labels, (mean, scale, opt.x), len(pairs), len(diff)


def train(recurrent, hypotheses, out):
    groups, sources = dataset(recurrent, hypotheses)
    for fold in range(5):
        labels, params, _, _ = fit([g for g in groups if g[0] != fold])
        counts = np.zeros(5, dtype=int)
        for k, x, y, old, label in groups:
            if k != fold:
                continue
            scores = rank.score(x, label, labels, params)
            pick, _ = enc.select(scores, old, 1.0)
            counts += [
                y[old],
                y[pick],
                y[pick] and not y[old],
                y[old] and not y[pick],
                pick != old,
            ]
        print("dev fold, before, after, gains, losses, changes", fold, *counts)
    labels, params, n, pairs = fit(groups)
    print(
        "eligible photos, boxes, informative photos, pairs",
        len(groups),
        sum(len(g[1]) for g in groups),
        n,
        pairs,
    )
    obj = dict(
        version=rank.VERSION,
        features=enc.FIELDS,
        labels=labels,
        sources=sources,
        **{
            k: v.tolist()
            for k, v in zip(("mean", "scale", "weight"), params, strict=True)
        },
    )
    with out.open("x") as fp:
        json.dump(obj, fp, sort_keys=True, allow_nan=False)
        fp.write("\n")
    print(hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recurrent", "hypotheses", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    train(args.recurrent, args.hypotheses, args.out)
