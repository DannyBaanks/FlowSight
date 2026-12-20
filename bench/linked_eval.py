"""Compare linked memory with context over the same blind multiscale proposals."""

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from multiscale_eval import panels
from selection_eval import (
    aggregate,
    client,
    digest,
    fetch,
    inspect,
    pixels,
    save,
    snapshot,
    transitions,
    utc,
    visual,
)

from flowsight_linked import POLICY
from flowsight_parts import VERSION as PARTS


def check(old, new):
    for key in ("regions", "multiscale", "selection", "coverage", "status"):
        if old.get(key) != new.get(key):
            raise ValueError("proposal or first-stage drift")
    trace = new["linked"]
    if trace["version"] != POLICY:
        raise ValueError("unexpected linked version")
    if trace["changed"]:
        first = new["hits"][0]
        if (
            first["box"] not in old["regions"]
            or first["scene"]
            or first["same_image"]
            or trace["box"] != first["box"]
            or trace["label"] != first["label"]
            or len({r["id"] for r in trace["neighbors"]}) < 2
        ):
            raise ValueError("unsupported replacement")
    elif old["hits"] != new["hits"]:
        raise ValueError("unreported change")


def check_parts(old, new):
    for key in ("regions", "coverage", "multiscale", "selection", "linked", "status"):
        if old.get(key) != new.get(key):
            raise ValueError("linked evidence drift")
    trace = new["parts"]
    if trace["version"] != PARTS or trace["changed"] != (old["hits"] != new["hits"]):
        raise ValueError("invalid parts trace")
    if trace["changed"]:
        hit = new["hits"][0]
        expected = old["linked"]
        if trace["reason"] in ("protect_object", "contradiction"):
            expected = expected["previous"]
        elif trace["reason"] != "corroborated":
            raise ValueError("unknown parts transition")
        if hit["label"] != expected["label"] or hit["box"] != expected["box"]:
            raise ValueError("invalid parts choice")


async def panel(name, rows, memory, known, out, parts=False):
    before, after = [], []
    async with client(memory) as old, client(memory) as new:
        with ThreadPoolExecutor(10) as pool, out.open("x") as fp:
            for start in range(0, len(rows), 10):
                batch = rows[start : start + 10]
                tasks = [
                    asyncio.get_running_loop().run_in_executor(pool, fetch, r)
                    for r in batch
                ]
                for row, raw in zip(batch, await asyncio.gather(*tasks)):
                    with pixels(raw) as path:
                        sha, _ = visual.load(path, None)
                        if sha in known:
                            raise ValueError("training or repeated photo")
                        known.add(sha)
                        a, b = await asyncio.gather(
                            old(
                                "recall",
                                image_path=path,
                                locator="multiscale",
                                selector="linked" if parts else "context",
                            ),
                            new(
                                "recall",
                                image_path=path,
                                locator="multiscale",
                                selector="parts" if parts else "linked",
                            ),
                        )
                    (check_parts if parts else check)(a, b)
                    before.append(inspect(row, a))
                    after.append(inspect(row, b))
                    save(fp, {"photo": row, "decoded": sha, "before": a, "after": b})
                print(utc(), name, len(before), flush=True)
    return {
        "before": aggregate(before),
        "after": aggregate(after),
        "changes": transitions(before, after),
        "sha256": digest(out.read_bytes()),
    }


async def run(memory, out, parts=False):
    os.umask(0o077)
    groups = panels()
    # Unfamiliar classes from the localization test lack semantic lessons.
    groups.pop("reserve")
    # Historical controls that did not inform the same-class crop guard.
    previous = json.loads(
        Path(__file__).with_name("decision_guard_plan.json").read_bytes()
    )
    groups["additional"] = previous["control"]
    base, known = snapshot(memory)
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
        if receipt["plan"] != digest(
            Path(__file__).with_name("coverage_plan.json").read_bytes()
        ):
            raise ValueError("coverage plan mismatch")
        known.update(receipt["decoded"])
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {
        "version": PARTS if parts else POLICY,
        "started": utc(),
        "python": sys.version,
        "command": sys.argv,
        "memory": base,
        "controls": digest(
            Path(__file__).with_name("decision_guard_plan.json").read_bytes()
        ),
    }

    async def evaluate(k, rows):
        result = await panel(k, rows, memory, known, out / (k + ".jsonl"), parts)
        report[k] = result
        print(k, result["before"]["total"], result["after"]["total"], flush=True)

    await asyncio.gather(*(evaluate(k, v) for k, v in groups.items()))
    if snapshot(memory)[0] != base:
        raise ValueError("memory changed")
    losses = {
        i
        for k in groups
        for metric in ("name", "joint")
        for i in report[k]["changes"]["both"][metric]["lost"]
    }
    report.update(
        finished=utc(),
        lost_ids=sorted(losses),
        status="REJECTED" if losses else "EXPERIMENTAL",
    )
    with (out / "report.json").open("x") as f:
        save(f, report)
    print(report["status"], report["lost_ids"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("memory", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument(
        "--parts", action="store_true", help="compare linked memory with graph review"
    )
    args = parser.parse_args()
    asyncio.run(run(args.memory, args.out, args.parts))
