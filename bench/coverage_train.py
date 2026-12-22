"""Fit class-independent cell and window regressions using separate image folds."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selection_eval import snapshot, partition, fetch
from visual_hour import pixels, digest, utc
import flowsight_memory as visual
from flowsight_coverage import VERSION, fitted, CELLS, cells, windows


def occupancy(size, refs):
    """Maximum fractional coverage by any reference rectangle, without using class identity."""
    grid = np.arange(CELLS)

    def span(start, extent, length):
        return np.clip((start + extent) * CELLS / length - grid, 0, 1) - np.clip(
            start * CELLS / length - grid, 0, 1
        )

    masks = [np.outer(span(y, h, size[1]), span(x, w, size[0])) for x, y, w, h in refs]
    return np.maximum.reduce(masks).ravel()


def overlaps(boxes, refs):
    xy = boxes[:, :2]
    end = xy + boxes[:, 2:]
    area = boxes[:, 2:].prod(axis=1)
    best = np.zeros(len(boxes))
    for x, y, w, h in refs:
        inter = np.maximum(
            0, np.minimum(end, (x + w, y + h)) - np.maximum(xy, (x, y))
        ).prod(axis=1)
        best = np.maximum(best, inter / np.maximum(1, area + w * h - inter))
    return best


def system(x, y, weights):
    a = np.column_stack((x, np.ones(len(x)), y))
    return (a.T * weights) @ a


def solve(total, scale):
    xx = total[:-1, :-1]
    penalty = scale * np.maximum(1e-8, xx.diagonal() - xx[-1] ** 2 / xx[-1, -1])
    penalty[-1] = 0
    return np.linalg.solve(xx + np.diag(penalty), total[:-1, -1])


def fit(rows, load, folds=5):
    """load(row) returns a 1280 x 14 x 14 feature grid. One fold per photo."""
    if folds < 2 or len(rows) < folds or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("need distinct training photos")
    groups = [0] * folds
    for i, row in enumerate(rows):
        features = cells(load(row))
        target = occupancy(row["size"], row["boxes"])
        groups[i % folds] += system(features, target, 1 / len(target))
    total = sum(groups)
    direction = solve(total, 1.0)
    held_out = [solve(total - group, 1.0) for group in groups]
    rank = 0
    for i, row in enumerate(rows):
        boxes, x = windows(row["size"], load(row), held_out[i % folds])
        y = overlaps(boxes, row["boxes"])
        # Give both the difficult near-misses and correct windows a voice.
        weights = np.ones(len(y)) / len(y)
        for level in (0.25, 0.5):
            positive = y >= level
            weights += 0.5 * positive / max(positive.sum(), 1)
        rank += system(x, 0.5 * y**2 + 0.5 * (y >= 0.5), weights / weights.sum())
    return direction, solve(rank, 0.03)


def install(memory, out, coefficients, receipt):
    """Copy a closed snapshot; never write to the source or replace a file."""
    visual.check_private_location(out)
    base, _ = snapshot(memory)
    raw = (memory / "memory.sqlite").read_bytes()
    if base != receipt["reference"] or digest(raw) != base:
        raise ValueError("reference snapshot changed")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    file = out / "memory.sqlite"
    # Private regardless of the caller's umask; O_EXCL never replaces a file.
    with os.fdopen(os.open(file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as fp:
        fp.write(raw)
    with closing(sqlite3.connect(file)) as db, db:
        db.execute("PRAGMA trusted_schema=OFF")
        if visual.attention.fitted(db) is None:
            raise ValueError("need a trained attention snapshot")
        db.execute(
            "CREATE TABLE coverage_fit(version TEXT PRIMARY KEY,direction BLOB,ranker BLOB,receipt TEXT)"
        )
        db.execute(
            "INSERT INTO coverage_fit VALUES (?,?,?,?)",
            (
                VERSION,
                *(np.asarray(v, dtype="<f8").tobytes() for v in coefficients),
                json.dumps(receipt, sort_keys=True),
            ),
        )
        fitted(db)


def train(plan, memory, out):
    os.umask(0o077)
    raw = plan.read_bytes()
    groups = json.loads(raw)
    train = groups["train"]
    partition(train, groups["dev"] + groups["fresh"])
    if not all(row["box"] for row in train):
        raise ValueError("object annotations required")
    base, _ = snapshot(memory)
    grids = {}
    decoded = set()
    with ThreadPoolExecutor(6) as pool:
        for start in range(0, len(train), 10):
            batch = train[start : start + 10]
            for row, data in zip(batch, pool.map(fetch, batch)):
                with pixels(data) as path:
                    sha, im = visual.load(path, None)
                    if sha in decoded:
                        raise ValueError("duplicate decoded photo")
                    decoded.add(sha)
                    grids[row["id"]] = visual.features([im], 448)[0]
            print(utc(), "train", len(grids), flush=True)
    coefficients = fit(train, lambda row: grids[row["id"]])
    receipt = dict(
        plan=digest(raw), reference=base, decoded=sorted(decoded), version=VERSION
    )
    install(memory, out, coefficients, receipt)
    print(utc(), VERSION, len(decoded), snapshot(out)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan", "memory", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    train(args.plan, args.memory, args.out)
