"""Isolate the value of linked views on confirmed crops with stratified folds."""

import argparse
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
from selection_eval import digest, save, snapshot, utc, visual

import flowsight_linked as linked


def classify(bank, labels, photos, train, test, views):
    """Compare the same three-neighbor vote with identical training photos."""
    reference = {k: bank[k][train] for k in views}
    means, center, weights = linked.metric(reference, labels[train], photos[train])
    similarity = np.stack(
        [
            linked.unit(bank[k][test] - means[k])
            @ linked.unit(reference[k] - means[k]).T
            for k in views
        ],
        axis=-1,
    )
    scores = 0.5 + (similarity - center) @ weights
    classes = np.unique(labels[train])
    votes = []
    for name in classes:
        vals = scores[:, labels[train] == name]
        if vals.shape[1] < 3:
            raise ValueError("need three independent reference photos per class")
        votes.append(np.sort(vals, axis=1)[:, -3:].mean(axis=1))
    return classes[np.argmax(votes, axis=0)]


def folds(labels, photos):
    if len(set(photos)) != len(photos) or len(set(labels)) < 2:
        raise ValueError("expected distinct photos from multiple classes")
    groups = np.empty(len(labels), int)
    for name in np.unique(labels):
        ids = np.flatnonzero(labels == name)
        if len(ids) < 5:
            raise ValueError("need five photos per class")
        groups[ids[np.argsort(photos[ids])]] = np.arange(len(ids)) % 5
    return groups


def run(memory, out):
    os.umask(0o077)
    base, _ = snapshot(memory)
    with closing(
        sqlite3.connect(
            (memory / "memory.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        rows = list(
            db.execute(
                "SELECT * FROM lessons WHERE withdrawn IS NULL AND encoder=? ORDER BY id",
                (visual.VERSION,),
            )
        )
        indices, views = linked.read(db, rows)
    selected = [rows[i] for i in indices]
    objects = np.stack([np.frombuffer(r["vector"], "<f4") for r in selected])
    bank = linked.split(objects, views)
    labels = np.array([r["label"] for r in selected])
    photos = np.array([r["sha"] for r in selected])
    groups = folds(labels, photos)
    configs = {
        "object": ["object"],
        "local": ["object", "small", "parts", "outline"],
        "linked": list(bank),
    }
    results = []
    for i in range(5):
        train, test = np.where(groups != i)[0], np.where(groups == i)[0]
        predictions = {
            k: classify(bank, labels, photos, train, test, v)
            for k, v in configs.items()
        }
        for j, idx in enumerate(test):
            results.append(
                {
                    "fold": i,
                    "id": selected[idx]["id"],
                    "photo": photos[idx],
                    "label": labels[idx],
                    "predictions": {k: v[j] for k, v in predictions.items()},
                }
            )
    if snapshot(memory)[0] != base:
        raise ValueError("memory changed")
    report = {
        "version": linked.VERSION,
        "memory": base,
        "timestamp": utc(),
        "command": sys.argv,
        "views": configs,
        "counts": {
            k: sum(r["predictions"][k] == r["label"] for r in results) for k in configs
        },
        "total": len(results),
        "rows": results,
    }
    with out.open("x") as fp:
        save(fp, report)
    print(report["counts"], "of", len(results))
    print(digest(out.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("memory", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.memory, args.out)
