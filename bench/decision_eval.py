"""Compare final box decisions via paired MCP calls with fixed proposals and labels."""

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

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
from flowsight_decision import VERSION


def check(a, b):
    for key in (
        "regions",
        "locator",
        "coverage",
        "status",
        "selection",
        "counterexample",
    ):
        if a.get(key) != b.get(key):
            raise ValueError("proposal or context drift")
    if a["hits"][1:] != b["hits"][1:] or len(a["hits"]) != len(b["hits"]):
        raise ValueError("retrieval drift")
    if not a["hits"]:
        return
    old, new = a["hits"][0], b["hits"][0]
    for key in ("label", "rank_score", "scene", "same_image"):
        if old[key] != new[key]:
            raise ValueError("class drift")
    changed = old["box"] != new["box"]
    trace = b.get("decision", {})
    if changed != trace.get("changed", False) or (
        changed
        and (
            new["box"] not in a["regions"]
            or old["scene"]
            or old["same_image"]
            or trace["previous"] != old["box"]
            or trace["challenger"] != new["box"]
        )
    ):
        raise ValueError("invalid box transition")


async def panel(rows, control, candidate, known, out):
    before, after = [], []
    changed = 0
    with ThreadPoolExecutor(6) as pool, out.open("x") as fp:
        for start in range(0, len(rows), 10):
            batch = rows[start : start + 10]
            for row, raw in zip(batch, pool.map(fetch, batch)):
                with pixels(raw) as path:
                    sha, _ = visual.load(path, None)
                    if sha in known:
                        raise ValueError("duplicate or training photo")
                    known.add(sha)
                    a, b = await asyncio.gather(
                        control(
                            "recall",
                            image_path=path,
                            locator="coverage",
                            selector="context",
                        ),
                        candidate(
                            "recall",
                            image_path=path,
                            locator="coverage",
                            selector="decision",
                        ),
                    )
                check(a, b)
                changed += int(b.get("decision", {}).get("changed", False))
                before.append(inspect(row, a))
                after.append(inspect(row, b))
                save(fp, dict(photo=row, decoded=sha, before=a, after=b))
            print(utc(), out.stem, len(before), flush=True)
    return dict(
        before=aggregate(before),
        after=aggregate(after),
        changes=transitions(before, after),
        changed=changed,
        sha256=digest(out.read_bytes()),
    )


async def run(plan, memory, out):
    os.umask(0o077)
    raw = plan.read_bytes()
    groups = json.loads(raw)
    partition(groups["train"], groups["control"] + groups["fresh"])
    partition(groups["control"], groups["fresh"])
    base, known = snapshot(memory)
    with closing(
        sqlite3.connect(
            (memory / "memory.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        row = db.execute(
            "SELECT receipt FROM decision_fit WHERE version=?", (VERSION,)
        ).fetchone()
        receipt = json.loads(row[0])
        known.update(
            json.loads(
                db.execute(
                    "SELECT receipt FROM coverage_fit WHERE version=?",
                    (visual.coverage.VERSION,),
                ).fetchone()[0]
            )["decoded"]
        )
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
        usable=receipt["usable"],
    )

    async def evaluate(part):
        # Both tasks run on the same loop. Registration in known happens
        # synchronously before either server receives a photo.
        async with client(memory) as a, client(memory) as b:
            report[part] = await panel(
                groups[part], a, b, known, out / (part + ".jsonl")
            )
            for stage in ("before", "after"):
                print(part, stage, report[part][stage]["total"], flush=True)

    await asyncio.gather(evaluate("control"), evaluate("fresh"))
    if snapshot(memory)[0] != base:
        raise ValueError("memory changed during evaluation")
    report.update(decision(report), finished=utc())
    if (
        report["status"] == "APPROVED"
        and not report["fresh"]["changes"]["both"]["joint"]["gain"]
    ):
        report["status"] = "NO_FRESH_GAIN"
    with (out / "report.json").open("x") as f:
        save(f, report)
    print(report["status"], report["new_joint_ids"], report["lost_ids"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan", "memory", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.plan, args.memory, args.out))
