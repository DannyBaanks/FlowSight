"""Test visual part graphs on held-out crops, including missing and shuffled cells."""

import argparse
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
from linked_folds import folds
from selection_eval import digest, save, snapshot, utc, visual

import flowsight_parts as parts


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
        rows = list(
            db.execute(
                "SELECT * FROM lessons WHERE withdrawn IS NULL AND encoder=? ORDER BY id",
                (visual.VERSION,),
            )
        )
        records = parts.read(db, rows)
    names = np.array([r[2] for r in records])
    photos = np.array([r[1] for r in records])
    groups = folds(names, photos)
    results = []
    for group in range(5):
        model = parts.fit([r for r, g in zip(records, groups) if g != group])
        for i in np.flatnonzero(groups == group):
            lesson, sha, name, data, mask = records[i]
            grid = parts.decode(data)
            permutation = np.random.default_rng(int(sha[:8], 16)).permutation(
                parts.COUNT
            )
            response = {"id": lesson, "sha": sha, "fold": group, "label": name}
            for mode, g, visible in (
                ("intact", grid, None),
                ("missing", grid, parts.XY[:, 0] >= 3),
                ("shuffled", grid[permutation], None),
            ):
                ranks = parts.match(model, g, visible)
                best = max(ranks, key=lambda x: x["appearance"], default={})
                target = next((q for q in ranks if q["label"] == name), {})
                response[mode] = {
                    "prediction": ranks[0]["label"] if ranks else None,
                    "appearance": best.get("label"),
                    "coherence": target.get("coherence", 0.0),
                }
            obj = parts.foreground(model, grid)
            fg = np.array(list(mask)) >= 50
            response["foreground"] = [
                int(np.count_nonzero((obj >= 0) & fg)),
                int(fg.sum()),
            ]
            response["background"] = [
                int(np.count_nonzero((obj < 0) & ~fg)),
                int((~fg).sum()),
            ]
            results.append(response)
    if snapshot(memory)[0] != base:
        raise ValueError("memory changed")
    metrics = {}
    for mode in ("intact", "missing", "shuffled"):
        metrics[mode] = {
            k: sum(r[mode][k] == r["label"] for r in results)
            for k in ("appearance", "prediction")
        }
        metrics[mode]["coherence"] = round(
            float(np.mean([r[mode]["coherence"] for r in results])), 5
        )
    for key in ("foreground", "background"):
        metrics[key] = np.sum([r[key] for r in results], axis=0).tolist()
    report = {
        "version": parts.VERSION,
        "timestamp": utc(),
        "command": sys.argv,
        "memory": base,
        "total": len(results),
        "metrics": metrics,
        "rows": results,
    }
    with out.open("x") as f:
        save(f, report)
    print(len(results), metrics)
    print(digest(out.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("memory", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.memory, args.out)
