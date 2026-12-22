"""Train the final box decision on prior coverage panels, without changing recall."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_decision as decision
import flowsight_memory as visual
from selection_eval import snapshot, partition, fetch
from visual_hour import pixels, digest, utc, overlap


def example(rows, memory, occupancy, row, sha, sp, vec, regions):
    full = [0, 0, *row["size"]]
    scores = np.clip(vec @ memory.T, -1, 1)
    hits, _, alts = visual._candidates(
        rows,
        sha,
        regions + [full],
        full,
        scores,
        "",
        {"locator": visual.attention.VERSION},
    )
    if not hits:
        return
    top = max(hits, key=lambda h: h["rank_score"])
    if top["scene"] or top["label"] != row["label"]:
        return
    pos, candidates = alts[top["label"]]
    args = candidates, row["size"], sp, rows, memory, scores, pos
    old, _ = visual.selection.choose(*args)
    x = decision.measure(*args, occupancy)
    y = np.array([overlap(c["box"], row["boxes"]) for c in candidates.values()])
    return x, y, list(candidates).index(old), list(candidates)


def load_memory(db):
    fit = visual._fit(db, "coverage")
    rows = db.execute(
        """SELECT * FROM lessons WHERE withdrawn IS NULL AND encoder=?
                         ORDER BY id LIMIT ?""",
        (visual.VERSION, visual.LIMIT),
    ).fetchall()
    memory = np.frombuffer(b"".join(r["vector"] for r in rows), "<f4").reshape(
        len(rows), 1280
    )
    return fit, rows, memory


def install(memory, out, weights, receipt):
    visual.check_private_location(out)
    raw = (memory / "memory.sqlite").read_bytes()
    if (
        snapshot(memory)[0] != receipt["reference"]
        or digest(raw) != receipt["reference"]
    ):
        raise ValueError("memory changed during training")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    file = out / "memory.sqlite"
    # Private regardless of the caller's umask; O_EXCL never replaces a file.
    with os.fdopen(os.open(file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as fp:
        fp.write(raw)
    with closing(sqlite3.connect(file)) as db, db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute(
            "CREATE TABLE decision_fit(version TEXT PRIMARY KEY,weights BLOB,receipt TEXT)"
        )
        db.execute(
            "INSERT INTO decision_fit VALUES(?,?,?)",
            (
                decision.VERSION,
                np.asarray(weights, dtype="<f8").tobytes(),
                json.dumps(receipt, sort_keys=True),
            ),
        )
        decision.fitted(db)


def train(plan, memory, out):
    os.umask(0o077)
    raw = plan.read_bytes()
    groups = json.loads(raw)
    partition(groups["train"], groups["control"] + groups["fresh"])
    partition(groups["control"], groups["fresh"])
    if not all(row["box"] for row in groups["train"]):
        raise ValueError("objects only")
    reference, known = snapshot(memory)
    with closing(
        sqlite3.connect(
            (memory / "memory.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        fit, rows, mem = load_memory(db)
        known.update(
            json.loads(
                db.execute(
                    "SELECT receipt FROM coverage_fit WHERE version=?",
                    (visual.coverage.VERSION,),
                ).fetchone()[0]
            )["decoded"]
        )
    samples = []
    decoded = set()
    with ThreadPoolExecutor(6) as pool:
        for start in range(0, len(groups["train"]), 10):
            batch = groups["train"][start : start + 10]
            for row, data in zip(batch, pool.map(fetch, batch)):
                with pixels(data) as path:
                    sha, im = visual.load(path, None)
                    if sha in known or sha in decoded:
                        raise ValueError("duplicate or previously trained photo")
                    decoded.add(sha)
                    regions, _, sp = visual._locate(im, "coverage", fit)
                    vec = visual.encode(im, regions + [[0, 0, *im.size]])
                sample = example(rows, mem, fit[2][0], row, sha, sp, vec, regions)
                if sample is not None and len(sample[0]) > 1:
                    samples.append(sample[:2])
            print(utc(), "train", len(decoded), "usable", len(samples), flush=True)
    weights = decision.fit(samples)
    receipt = dict(
        reference=reference,
        plan=digest(raw),
        decoded=sorted(decoded),
        usable=len(samples),
    )
    install(memory, out, weights, receipt)
    print(utc(), decision.VERSION, snapshot(out)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan", "memory", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    train(args.plan, args.memory, args.out)
