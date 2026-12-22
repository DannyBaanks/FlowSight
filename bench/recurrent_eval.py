"""Evaluate extra coverage separately from final choices on frozen COCO plans."""

import argparse
import asyncio
import json
import multiprocessing
import os
import resource
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from guided_eval import check_pixels, prior, small, write
from selection_eval import client, digest, pixels, save, snapshot, utc, visual

import flowsight_recurrent as recurrent
from flowsight_relations import iou

PANELS = ("reserve", "reserve2", "fresh")
SOURCE = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"


def download(item):
    key, expected = item
    if type(key) is not int or key <= 0:
        raise ValueError("invalid photo ID")
    for base in (
        SOURCE,
        "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017/",
        SOURCE,
    ):
        try:
            with urlopen(base + f"{key:012d}.jpg", timeout=25) as response:
                raw = response.read(5_000_001)
        except OSError:
            continue
        if len(raw) > 5_000_000 or (expected and digest(raw) != expected):
            raise ValueError(f"invalid source {key}")
        return raw
    raise ValueError(f"unavailable photo {key}")


def predict(raw):
    with pixels(raw) as path:
        begin = time.perf_counter()
        base = visual.recall(path, locator="multiscale", selector="guided")
        middle = time.perf_counter()
        result = visual.recall(
            path, locator="multiscale", selector="recurrent", guided_details=True
        )
        end = time.perf_counter()
    return (
        base,
        result,
        [middle - begin, end - middle],
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def check(base, result):
    a, b = base["hits"], result["hits"]
    trace = result["recurrent"]
    if (
        len(base["regions"]) != 10
        or result["regions"] != base["regions"]
        or a[1:] != b[1:]
        or [h["label"] for h in a] != [h["label"] for h in b]
        or trace["changed"] != (a != b)
        or result["parts"] != base["parts"]
        or result["linked"] != base["linked"]
    ):
        raise ValueError("baseline drift")
    new = [r["box"] for r in trace["proposals"]]
    if (
        len(new) > recurrent.BUDGET
        or len(trace["frames"]) > recurrent.MAX_ZOOMS
        or len(trace["global"]) > len(new)
        or len({tuple(b) for b in new}) != len(new)
    ):
        raise ValueError("budget drift")
    if trace["changed"] and (
        b[0]["box"] != new[trace["chosen"]]
        or a[0]["box"] != trace["previous"]
        or b[0]["scene"]
        or b[0]["rank_score"] != a[0]["rank_score"]
        or not any(
            row["index"] == trace["chosen"] and row["id"] == b[0]["id"]
            for row in trace["candidates"]
        )
    ):
        raise ValueError("invalid replacement")


def metrics(p, base, result):
    def overlap(box):
        return max(iou(box, b) for b in p["boxes"])

    trace = result["recurrent"]
    old = base["regions"]
    extra = [r["box"] for r in trace["proposals"]]
    global_only = trace["global"]

    def available(boxes):
        return any(overlap(b) >= 0.5 for b in boxes)

    h = next(iter(base["hits"]), {})
    name = h.get("label") == p["label"]
    record = {
        "id": p["id"],
        "label": p["label"],
        "name": name,
        "small": small(p),
        "original": available(old),
        "expanded": available(old + extra),
        "matched_zoom": available(old + extra[: len(global_only)]),
        "matched_global": available(old + global_only),
        "budget": len(extra),
        "matched_budget": len(global_only),
        "changed": trace["changed"],
    }
    for key, answer in (("before", base), ("after", result)):
        hit = next(iter(answer["hits"]), None)
        value = overlap(hit["box"]) if hit and not hit["scene"] else 0.0
        record[key + "_iou"] = value
        record[key] = name and value >= 0.5
    return record


def summary(rows):
    if not rows:
        raise ValueError("empty panel")
    change = np.array([int(r["after"]) - int(r["before"]) for r in rows])
    boot = np.random.default_rng(1220).choice(change, (10000, len(rows))).mean(1)
    return {
        "n": len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "name",
                "original",
                "expanded",
                "matched_global",
                "matched_zoom",
                "budget",
                "matched_budget",
                "changed",
                "before",
                "after",
            )
        },
        "gains": [r["id"] for r in rows if r["after"] and not r["before"]],
        "losses": [r["id"] for r in rows if r["before"] and not r["after"]],
        "new_boxes": [r["id"] for r in rows if r["expanded"] and not r["original"]],
        "new_joint": [r["id"] for r in rows if r["after"] and not r["original"]],
        "delta_pp95": np.round(np.percentile(boot, [2.5, 97.5]) * 100, 2).tolist(),
    }


def load_plan(args):
    memory = args.prior / "experiment"
    base, known, excluded, _ = prior(args.prior, memory)
    prior_rows = {}
    for panel in PANELS:
        folder = args.history / "panels" / panel
        raw = (folder / "raw.jsonl").read_bytes()
        if digest(raw) != json.loads((folder / "report.json").read_bytes())["raw"]:
            raise ValueError("damaged historical panel")
        rows = [json.loads(s) for s in raw.splitlines()]
        for row in rows:
            key = row["photo"]["id"]
            if key in prior_rows:
                raise ValueError("duplicate historical photo")
            prior_rows[key] = row
            known.add(row["decoded"])
            excluded.add(key)
        if args.panel == panel:
            plan = [r["photo"] for r in rows]
    if args.panel == "new":
        plan = list(json.loads(args.plan.read_bytes()).values())
        if any(p["id"] in excluded for p in plan):
            raise ValueError("already seen")
    if len(plan) != 100 or len({r["id"] for r in plan}) != 100:
        raise ValueError("invalid panel")
    return base, known, plan, prior_rows


async def run(args):
    base_hash, seen, plan, history = load_plan(args)
    memory = args.prior / "experiment"
    os.environ["FLOWSIGHT_VISUAL_DIR"] = str(memory.resolve())
    args.out.mkdir(mode=0o700, parents=True)
    write(
        args.out / "plan.json",
        {
            "command": sys.argv,
            "started": utc(),
            "memory": base_hash,
            "policy": recurrent.VERSION,
            "source": SOURCE,
            "plan": plan,
            "small": sum(map(small, plan)),
            "classes": dict(Counter(r["label"] for r in plan)),
        },
    )
    if args.panel != "new":
        for p in plan:
            seen.remove(history[p["id"]]["decoded"])
    raw_path = args.out / "raw.jsonl"
    scores = []
    times = []
    peak = 0
    async with client(memory) as call:
        with (
            ThreadPoolExecutor(6) as downloads,
            ProcessPoolExecutor(
                args.workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool,
            raw_path.open("x") as out,
        ):
            iterator = iter(plan)
            while batch := list(islice(iterator, 12)):
                pending = []
                for p in batch:
                    prior_row = history.get(p["id"], {})
                    pending.append(
                        downloads.submit(download, (p["id"], prior_row.get("sha256")))
                    )
                work = []
                for future in pending:
                    data = future.result()
                    work.append(pool.submit(predict, data))
                for p, source, task in zip(batch, pending, work, strict=True):
                    data = source.result()
                    base, result, seconds, rss = await asyncio.wrap_future(task)
                    check(base, result)
                    with pixels(data) as path:
                        sha, im = visual.load(path, None)
                        check_pixels(im, p, seen)
                        if not scores:
                            mcp = await call(
                                "recall",
                                image_path=path,
                                selector="recurrent",
                                locator="multiscale",
                            )
                            if (
                                mcp["hits"] != result["hits"]
                                or mcp["regions"] != result["regions"]
                                or mcp["recurrent"]
                                != {
                                    k: v
                                    for k, v in result["recurrent"].items()
                                    if k != "global"
                                }
                            ):
                                raise ValueError("MCP mismatch")
                    if args.panel != "new":
                        old = history[p["id"]]
                        if (
                            old["decoded"] != sha
                            or old["photo"] != p
                            or base["hits"] != old["result"]["hits"]
                            or base["regions"] != old["result"]["regions"]
                        ):
                            raise ValueError("historical drift")
                    score = metrics(p, base, result)
                    if args.previews:
                        im.convert("RGB").save(args.out / f"{p['id']}.webp", quality=85)
                    save(
                        out,
                        {
                            "photo": p,
                            "decoded": sha,
                            "sha256": digest(data),
                            "base": base,
                            "result": result,
                            "metrics": score,
                            "seconds": seconds,
                        },
                    )
                    scores.append(score)
                    times.append(seconds)
                    peak = max(peak, rss)
                    if len(scores) % 10 == 0:
                        print(utc(), args.panel, len(scores), flush=True)
    if snapshot(memory)[0] != base_hash:
        raise ValueError("memory changed")
    report = summary(scores)
    report.update(
        finished=utc(),
        raw=digest(raw_path.read_bytes()),
        worker_kib=peak,
        median_ms=np.round(np.median(times, axis=0) * 1000, 2).tolist(),
        subsets={
            key: summary(group)
            for key, group in (
                ("small", [r for r in scores if r["small"]]),
                ("other", [r for r in scores if not r["small"]]),
            )
            if group
        },
    )
    write(args.out / "report.json", report)
    print(
        args.panel,
        report["original"],
        report["expanded"],
        report["before"],
        report["after"],
        report["gains"],
        report["losses"],
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "history", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--panel", choices=(*PANELS, "new"), required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--previews", action="store_true")
    args = parser.parse_args()
    if args.panel == "new" and not args.plan:
        parser.error("--plan required for new photos")
    asyncio.run(run(args))
