"""Blind paired evaluation against Recurrent-3 on new COCO panels."""

import argparse
import asyncio
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
from guided_eval import check_pixels, write
from recurrent_eval import download, load_plan, metrics, summary
from selection_eval import client, digest, pixels, save, snapshot, utc, visual

import flowsight_box_encoder as enc
from flowsight_relations import iou


def predict(raw):
    with pixels(raw) as path:
        start = time.perf_counter()
        base = visual.recall(
            path, locator="multiscale", selector="recurrent", guided_details=True
        )
        middle = time.perf_counter()
        result = visual.recall(
            path, locator="multiscale", selector="hypotheses", guided_details=True
        )
        end = time.perf_counter()
    return base, result, [middle - start, end - middle]


def audit(p, base, result):
    trace = result["hypotheses"]
    if (
        any(base[key] != result[key] for key in base if key != "hits")
        or base["hits"][1:] != result["hits"][1:]
        or [h["label"] for h in base["hits"]] != [h["label"] for h in result["hits"]]
        or trace["changed"] != (base["hits"] != result["hits"])
        or trace["verification"] != "PENDING"
    ):
        raise ValueError("drift in baseline, proposals, class or verification")
    score = metrics(p, base, result)
    score["changed"] = trace["changed"]
    score["reason"] = trace["reason"]
    score["challenge"] = trace.get("challenger") != trace.get("incumbent")
    score["unfiltered"] = score["before"]
    if "chosen" in trace:
        rows = enc.candidates(base)
        old = base["hits"][0]
        hit = result["hits"][0]
        chosen = rows[trace["chosen"]]
        if (
            hit["box"] != chosen[2]
            or hit["id"] != chosen[4]["id"]
            or hit["rank_score"] != old["rank_score"]
            or rows[trace["incumbent"]][2] != old["box"]
        ):
            raise ValueError("unapproved box")
        box = rows[trace["challenger"]][2]
        score["unfiltered"] = score["name"] and any(
            iou(box, b) >= 0.5 for b in p["boxes"]
        )
    return score


def report(scores):
    changes = [r for r in scores if r["challenge"]]
    count = sum(r["changed"] for r in scores)
    net = sum(int(r["unfiltered"]) - int(r["before"]) for r in changes)
    return summary(scores) | {
        "challenged": len(changes),
        "unfiltered": sum(r["unfiltered"] for r in scores),
        "unfiltered_gained": sum(r["unfiltered"] and not r["before"] for r in scores),
        "unfiltered_lost": sum(r["before"] and not r["unfiltered"] for r in scores),
        "random_net_expected": count * net / max(1, len(changes)),
        "changed_incorrect": sum(r["changed"] and not r["after"] for r in scores),
        "opportunities": sum(r["name"] and r["expanded"] for r in scores),
    }


async def run(args):
    args.panel = "new"
    base_hash, seen, plan, history = load_plan(args)
    memory = args.prior / "experiment"
    os.environ["FLOWSIGHT_VISUAL_DIR"] = str(memory.resolve())
    ids = set(history)
    sources = {row["sha256"] for row in history.values()}
    for folder in [args.recurrent / "new", *args.exclude]:
        raw = (folder / "raw.jsonl").read_bytes()
        if digest(raw) != json.loads((folder / "report.json").read_bytes())["raw"]:
            raise ValueError("invalid earlier panel")
        for row in map(json.loads, raw.splitlines()):
            seen.add(row["decoded"])
            ids.add(row["photo"]["id"])
            sources.add(row["sha256"])
    if ids.intersection(p["id"] for p in plan):
        raise ValueError("reused photo")
    args.out.mkdir(mode=0o700, parents=True)
    write(
        args.out / "plan.json",
        {
            "command": sys.argv,
            "started": utc(),
            "memory": base_hash,
            "model": enc.SHA256,
            "plan": plan,
        },
    )
    scores, times = [], []
    raw_path = args.out / "raw.jsonl"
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
                images = list(downloads.map(download, [(p["id"], None) for p in batch]))
                jobs = [pool.submit(predict, data) for data in images]
                for p, data, task in zip(batch, images, jobs, strict=True):
                    base, result, seconds = await asyncio.wrap_future(task)
                    source = digest(data)
                    if source in sources:
                        raise ValueError("reused JPEG")
                    sources.add(source)
                    with pixels(data) as path:
                        sha, im = visual.load(path, None)
                        check_pixels(im, p, seen)
                        if not scores or result["hypotheses"]["changed"]:
                            mcp = await call(
                                "recall",
                                image_path=path,
                                selector="hypotheses",
                                locator="multiscale",
                            )
                            if any(
                                mcp[k] != result[k]
                                for k in ("hits", "regions", "hypotheses", "status")
                            ):
                                raise ValueError("MCP mismatch")
                    score = audit(p, base, result)
                    if args.previews:
                        im.convert("RGB").save(args.out / f"{p['id']}.webp", quality=85)
                    save(
                        out,
                        {
                            "photo": p,
                            "decoded": sha,
                            "sha256": source,
                            "base": base,
                            "result": result,
                            "metrics": score,
                            "seconds": seconds,
                        },
                    )
                    scores.append(score)
                    times.append(seconds)
                    if len(scores) % 10 == 0:
                        print(utc(), len(scores), flush=True)
    if snapshot(memory)[0] != base_hash:
        raise ValueError("memory changed")
    info = report(scores)
    info.update(
        finished=utc(),
        raw=digest(raw_path.read_bytes()),
        median_ms=np.round(np.median(times, axis=0) * 1000, 2).tolist(),
        small=report([r for r in scores if r["small"]])
        if any(r["small"] for r in scores)
        else None,
    )
    write(args.out / "report.json", info)
    print(
        info["before"], info["unfiltered"], info["after"], info["gains"], info["losses"]
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "history", "recurrent", "out", "plan"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--previews", action="store_true")
    asyncio.run(run(parser.parse_args()))
