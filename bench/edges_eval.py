"""Paired evaluation of edges-1 after Ranked on frozen COCO plans.

One visual_recall(selector="edges") per photo. Ranked's box is edges.previous,
Recurrent-3's box is ranked.previous_hit when Ranked changed it. Reference
boxes are used only after the prediction, to score it.
"""

import argparse
import asyncio
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from guided_eval import check_pixels, write
from pairwise_eval import prepare
from recurrent_eval import download
from selection_eval import client, digest, pixels, save, snapshot, utc, visual

import flowsight_edges as edges
import flowsight_pairwise as rank
from flowsight_relations import iou

THRESHOLDS = (0.5, 0.75)


def predict(raw):
    with pixels(raw) as path:
        start = time.perf_counter()
        result = visual.recall(
            path, locator="multiscale", selector="edges", guided_details=True
        )
        return result, time.perf_counter() - start


def boxes(p, result):
    hits = result["hits"]
    hit = hits[0] if hits else None
    if not hit or hit["scene"]:
        return "", None, None, None
    trace = result.get("edges", {})
    final = hit["box"]
    ranked = trace.get("previous", final)
    rt = result.get("ranked", {})
    recurrent = rt["previous_hit"]["box"] if rt.get("changed") else ranked
    return hit["label"], recurrent, ranked, final


def measure(p, result):
    label, recurrent, ranked, final = boxes(p, result)
    name = label == p["label"]

    def overlap(b):
        return max(iou(b, g) for g in p["boxes"]) if b else 0.0

    record = {
        "id": p["id"],
        "label": p["label"],
        "pred": label,
        "name": name,
        "changed": bool(result.get("edges", {}).get("changed")),
        "moves": result.get("edges", {}).get("moves", {}),
    }
    for key, b in (("recurrent", recurrent), ("ranked", ranked), ("edges", final)):
        value = overlap(b)
        record[key + "_iou"] = value
        for t in THRESHOLDS:
            record[f"{key}@{t}"] = name and value >= t
    return record


def paired(rows, a, b, t, seed=1222, draws=10000):
    x = np.array([r[f"{a}@{t}"] for r in rows], dtype=float)
    y = np.array([r[f"{b}@{t}"] for r in rows], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rows), size=(draws, len(rows)))
    diff = (y[idx] - x[idx]).mean(axis=1) * 100
    return {
        a: int(x.sum()),
        b: int(y.sum()),
        "gains": [r["id"] for r in rows if r[f"{b}@{t}"] and not r[f"{a}@{t}"]],
        "losses": [r["id"] for r in rows if r[f"{a}@{t}"] and not r[f"{b}@{t}"]],
        "delta_pp95": np.round(np.percentile(diff, [2.5, 97.5]), 2).tolist(),
    }


def report(rows):
    out = {
        "photos": len(rows),
        "name": sum(r["name"] for r in rows),
        "changed": sum(r["changed"] for r in rows),
        "mean_iou_given_name": {
            k: round(float(np.mean([r[k + "_iou"] for r in rows if r["name"]] or [0])), 4)
            for k in ("recurrent", "ranked", "edges")
        },
    }
    for t in THRESHOLDS:
        out[f"iou{t}"] = {
            "ranked_vs_edges": paired(rows, "ranked", "edges", t),
            "recurrent_vs_edges": paired(rows, "recurrent", "edges", t),
        }
    return out


async def run(args):
    base_hash, seen, sources, plan = prepare(args)
    memory = args.prior / "experiment"
    os.environ["FLOWSIGHT_VISUAL_DIR"] = str(memory.resolve())
    args.out.mkdir(mode=0o700, parents=True)
    write(
        args.out / "plan.json",
        {
            "command": sys.argv,
            "started": utc(),
            "memory": base_hash,
            "model": rank.SHA256,
            "edges": edges.SHA256,
            "plan": plan,
        },
    )
    rows, times, checked = [], [], set()
    raw = args.out / "raw.jsonl"
    async with client(memory) as call:
        with (
            ThreadPoolExecutor(6) as downloads,
            ProcessPoolExecutor(
                args.workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool,
            raw.open("x") as out,
        ):
            for start in range(0, len(plan), 10):
                batch = plan[start : start + 10]
                images = list(downloads.map(download, [(p["id"], None) for p in batch]))
                jobs = [pool.submit(predict, data) for data in images]
                for p, data, job in zip(batch, images, jobs, strict=True):
                    result, seconds = await asyncio.wrap_future(job)
                    source = digest(data)
                    if source in sources:
                        raise ValueError("duplicate JPEG")
                    sources.add(source)
                    changed = bool(result.get("edges", {}).get("changed"))
                    with pixels(data) as path:
                        sha, im = visual.load(path, None)
                        check_pixels(im, p, seen)
                        if changed not in checked:
                            actual = await call(
                                "recall",
                                image_path=path,
                                selector="edges",
                                locator="multiscale",
                            )
                            if any(
                                actual.get(k) != result.get(k)
                                for k in ("hits", "regions", "ranked", "edges", "status")
                            ):
                                raise ValueError("MCP mismatch")
                            checked.add(changed)
                    score = measure(p, result)
                    save(
                        out,
                        {
                            "photo": p,
                            "decoded": sha,
                            "sha256": source,
                            "result": result,
                            "metrics": score,
                            "seconds": seconds,
                        },
                    )
                    rows.append(score)
                    times.append(seconds)
                print(utc(), len(rows), flush=True)
    if snapshot(memory)[0] != base_hash:
        raise ValueError("memory changed")
    info = report(rows) | {
        "finished": utc(),
        "raw": digest(raw.read_bytes()),
        "median_ms": round(float(np.median(times)) * 1000, 2),
        "mcp_checked": sorted(checked),
    }
    write(args.out / "report.json", info)
    print(json.dumps({k: info[k] for k in ("photos", "name", "changed")}))
    for t in THRESHOLDS:
        r = info[f"iou{t}"]["ranked_vs_edges"]
        print(t, r["ranked"], r["edges"], len(r["gains"]), len(r["losses"]), r["delta_pp95"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "history", "recurrent", "hypotheses", "out", "plan"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    asyncio.run(run(parser.parse_args()))
