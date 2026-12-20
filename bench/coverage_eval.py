"""Paired MCP test on a locked plan. Both sides read the same private snapshot."""

from __future__ import annotations
import argparse
import asyncio
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import sys

from selection_eval import (
    aggregate,
    client,
    decision,
    digest,
    fetch,
    inspect,
    partition,
    pixels,
    save,
    snapshot,
    transitions,
    utc,
    visual,
)
from flowsight_coverage import VERSION


async def panel(rows, control, candidate, known, out):
    before, after = [], []
    with ThreadPoolExecutor(6) as pool, out.open("x") as fp:
        for start in range(0, len(rows), 10):
            batch = rows[start : start + 10]
            for row, raw in zip(batch, pool.map(fetch, batch)):
                with pixels(raw) as path:
                    sha, _ = visual.load(path, None)
                    if sha in known:
                        raise ValueError("training photo or duplicate in evaluation")
                    known.add(sha)
                    a, b = await asyncio.gather(
                        control("recall", image_path=path, locator="learned"),
                        candidate("recall", image_path=path, locator="coverage"),
                    )
                    blind = await candidate(
                        "recall", image_path=path, locator="coverage", propose_only=True
                    )
                if (
                    len(b["regions"]) != 10
                    or len(set(map(tuple, b["regions"]))) != 10
                    or a["regions"][:8] != b["regions"][:8]
                    or blind["regions"] != b["regions"]
                    or blind["hits"]
                    or sum(x != y for x, y in zip(a["regions"], b["regions"])) > 1
                    or b["coverage"]["changed"] != (a["regions"] != b["regions"])
                ):
                    raise ValueError("proposal invariant violated")
                before.append(inspect(row, a))
                after.append(inspect(row, b))
                save(fp, dict(photo=row, decoded=sha, before=a, after=b, blind=blind))
            print(utc(), out.stem, len(before), flush=True)
    return dict(
        before=aggregate(before),
        after=aggregate(after),
        changes=transitions(before, after),
        sha256=digest(out.read_bytes()),
    )


async def run(plan, memory, out):
    os.umask(0o077)
    raw = plan.read_bytes()
    groups = json.loads(raw)
    partition(groups["train"], groups["dev"] + groups["fresh"])
    partition(groups["dev"], groups["fresh"])
    base, known = snapshot(memory)
    with closing(
        sqlite3.connect(
            (memory / "memory.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        row = db.execute(
            "SELECT receipt FROM coverage_fit WHERE version=?", (VERSION,)
        ).fetchone()
        receipt = json.loads(row[0])
    if receipt["plan"] != digest(raw) or len(set(receipt["decoded"])) != len(
        groups["train"]
    ):
        raise ValueError("training plan mismatch")
    known.update(receipt["decoded"])
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(
        version=VERSION,
        started=utc(),
        python=sys.version,
        command=sys.argv,
        memory=base,
        plan=digest(raw),
    )
    async with client(memory) as a, client(memory) as b:
        for part, key in [("control", "dev"), ("fresh", "fresh")]:
            report[part] = await panel(
                groups[key], a, b, known, out / (part + ".jsonl")
            )
            for stage in ("before", "after"):
                print(part, stage, report[part][stage]["total"], flush=True)
    if snapshot(memory)[0] != base:
        raise ValueError("memory changed during evaluation")
    report.update(decision(report), finished=utc())
    with (out / "report.json").open("x") as f:
        save(f, report)
    print(decision(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan", "memory", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.plan, args.memory, args.out))
