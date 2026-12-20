"""Attach multi-scale embeddings to verified lessons in a new private snapshot."""

import argparse
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from selection_eval import digest, fetch, pixels, snapshot, utc, visual

import flowsight_linked as linked


def train(memory, out):
    os.umask(0o077)
    visual.check_private_location(out)
    source, _ = snapshot(memory)
    plan = Path(__file__).with_name("coverage_plan.json")
    raw = plan.read_bytes()
    with closing(
        sqlite3.connect(
            (memory / "memory.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        receipt = json.loads(
            db.execute(
                "SELECT receipt FROM coverage_fit WHERE version=?",
                (visual.coverage.VERSION,),
            ).fetchone()[0]
        )
        if receipt["plan"] != digest(raw):
            raise ValueError("incorrect training plan")
        lessons = {
            sha: (idx, label, json.loads(box))
            for idx, label, box, sha in db.execute(
                "SELECT id,label,box,sha FROM lessons WHERE positive=1 AND scene=0 AND withdrawn IS NULL AND encoder=?",
                (visual.VERSION,),
            )
        }
        if (
            len(lessons)
            != db.execute(
                "SELECT COUNT(*) FROM lessons WHERE positive=1 AND scene=0 AND withdrawn IS NULL"
            ).fetchone()[0]
        ):
            raise ValueError("expected one compatible object lesson per photo")
    if out.exists():
        raise FileExistsError(out)
    rows = json.loads(raw)["train"]
    found = {}
    decoded = set()
    with ThreadPoolExecutor(10) as pool:
        for i in range(0, len(rows), 10):
            batch = rows[i : i + 10]
            for row, data in zip(batch, pool.map(fetch, batch)):
                with pixels(data) as path:
                    sha, im = visual.load(path, None)
                if sha in decoded:
                    raise ValueError("duplicate training image")
                decoded.add(sha)
                if sha not in lessons:
                    continue
                idx, label, box = lessons[sha]
                if label != row["label"]:
                    raise ValueError("lesson mismatch")
                visual.px._crop(im, box)
                found[idx] = linked.describe(im, [box], visual.features)[0]
            print(utc(), len(decoded), len(found), flush=True)
    if decoded != set(receipt["decoded"]) or len(found) != len(lessons) or not found:
        raise ValueError("incomplete backfill")
    original = (memory / "memory.sqlite").read_bytes()
    if digest(original) != source or snapshot(memory)[0] != source:
        raise ValueError("source changed")
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    target = out / "memory.sqlite"
    with target.open("xb") as fp:
        fp.write(original)
    with closing(sqlite3.connect(target)) as db, db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN IMMEDIATE")
        for idx, vec in sorted(found.items()):
            linked.store(db, idx, vec)
    print(utc(), linked.VERSION, len(found), snapshot(out)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.memory, args.out)
