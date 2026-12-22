"""Compare blind Coverage-1 and zoom by MCP. The new classes test localization only."""

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from time import perf_counter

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

from flowsight_multiscale import MAX_CROPS, VERSION

HERE = Path(__file__).resolve().parent


def panels():
    previous = json.loads((HERE / "decision_guard_plan.json").read_bytes())
    coverage = json.loads((HERE / "coverage_plan.json").read_bytes())
    rows = previous["fresh"]
    split = previous["standard_count"]
    groups = {"standard": rows[:split], "small": [], "large": []}
    for r in rows[split:]:
        w, h = r["size"]
        area = r["box"][2] * r["box"][3] / (w * h)
        groups["large" if area > 0.9 else "small"].append(r)
    reserve = json.loads((HERE / "multiscale_fresh.json").read_bytes())
    all_rows = rows + reserve
    prior = coverage["train"] + previous["train"] + previous["control"]
    for key in ("id", "sha256"):
        seen = {r[key] for r in prior}
        for r in all_rows:
            if r[key] in seen or not r["boxes"]:
                raise ValueError("duplicate or unannotated photo")
            seen.add(r[key])
    return {**groups, "reserve": reserve}


def check(old, new, size):
    a, b = old["regions"], new["regions"]
    trace = new["multiscale"]
    changed = [i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if (
        trace["version"] != VERSION
        or not 0 <= trace["crops"] <= MAX_CROPS
        or sorted(trace["slots"]) != changed
        or a[:7] != b[:7]
    ):
        raise ValueError("invalid zoom trace or protected regions")
    for boxes in (a, b):
        if len(boxes) != 10 or len(set(map(tuple, boxes))) != 10:
            raise ValueError("invalid proposal budget")
        for x, y, w, h in boxes:
            if min(x, y) < 0 or min(w, h) < 8 or x + w > size[0] or y + h > size[1]:
                raise ValueError("out of bounds")


async def panel(name, rows, memory, known, out):
    before, after = [], []
    crops = swaps = 0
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
                            raise ValueError("duplicate or training photo")
                        known.add(sha)

                        async def blind(call, locator):
                            t = perf_counter()
                            result = await call(
                                "recall",
                                image_path=path,
                                locator=locator,
                                propose_only=True,
                            )
                            if result["hits"] or result["status"] != "PROPOSALS":
                                raise ValueError("expected blind output")
                            return result, round(1000 * (perf_counter() - t), 2)

                        (a, ta), (b, tb) = await asyncio.gather(
                            blind(old, "coverage"), blind(new, "multiscale")
                        )
                        check(a, b, row["size"])
                        crops += b["multiscale"]["crops"]
                        swaps += len(b["multiscale"]["slots"])
                        if name != "reserve":
                            x, y = await asyncio.gather(
                                old(
                                    "recall",
                                    image_path=path,
                                    locator="coverage",
                                    selector="context",
                                ),
                                new(
                                    "recall",
                                    image_path=path,
                                    locator="multiscale",
                                    selector="context",
                                ),
                            )
                            if (
                                x["regions"] != a["regions"]
                                or y["regions"] != b["regions"]
                            ):
                                raise ValueError("blind/recall proposal drift")
                            a, b = x, y
                    for result, records in ((a, before), (b, after)):
                        entry = inspect(row, result)
                        if name == "reserve":
                            del entry["metrics"]["both"]
                        records.append(entry)
                    save(
                        fp,
                        {
                            "photo": row,
                            "decoded": sha,
                            "before": a,
                            "after": b,
                            "blind_ms": [ta, tb],
                        },
                    )
                print(utc(), name, len(before), flush=True)
    return {
        "before": aggregate(before),
        "after": aggregate(after),
        "changes": transitions(before, after),
        "crops": crops,
        "slots": swaps,
        "sha256": digest(out.read_bytes()),
    }


async def run(memory, out):
    os.umask(0o077)
    groups = panels()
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
        if receipt["plan"] != digest((HERE / "coverage_plan.json").read_bytes()):
            raise ValueError("coverage training plan mismatch")
        known.update(receipt["decoded"])
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {
        "version": VERSION,
        "started": utc(),
        "python": sys.version,
        "command": sys.argv,
        "memory": base,
        "plans": {
            f: digest((HERE / f).read_bytes())
            for f in ("decision_guard_plan.json", "multiscale_fresh.json")
        },
    }

    async def evaluate(name, rows):
        res = await panel(name, rows, memory, known, out / (name + ".jsonl"))
        report[name] = res
        print(name, res["before"]["total"], res["after"]["total"], flush=True)

    await asyncio.gather(*(evaluate(k, v) for k, v in groups.items()))
    if snapshot(memory)[0] != base:
        raise ValueError("memory changed")
    losses = {
        i
        for k in groups
        for mode in report[k]["changes"].values()
        for item in mode.values()
        for i in item["lost"]
    }
    report.update(
        finished=utc(),
        lost_ids=sorted(losses),
        status="REJECTED" if losses else "EXPERIMENTAL",
    )
    with (out / "report.json").open("x") as fp:
        save(fp, report)
    print(report["status"], report["lost_ids"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("memory", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.memory, args.out))
