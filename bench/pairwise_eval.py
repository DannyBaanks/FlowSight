"""Paired blind localization with fixed proposals, label, memory and weights."""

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
from hypotheses_eval import audit
from recurrent_eval import download, load_plan, metrics, summary
from selection_eval import client, digest, pixels, save, snapshot, utc, visual

import flowsight_box_encoder as enc
import flowsight_pairwise as rank

MODES = ("recurrent", "hypotheses", "ranked")


def predict(raw):
    with pixels(raw) as path:
        answers, times = [], []
        for selector in MODES:
            start = time.perf_counter()
            answers.append(
                visual.recall(
                    path, locator="multiscale", selector=selector, guided_details=True
                )
            )
            times.append(time.perf_counter() - start)
        return *answers, times


def measure(p, base, control, result):
    audit(p, base, control)
    trace = result["ranked"]
    if (
        any(base[k] != result[k] for k in base if k != "hits")
        or base["hits"][1:] != result["hits"][1:]
        or [h["label"] for h in base["hits"]] != [h["label"] for h in result["hits"]]
        or trace["changed"] != (base["hits"] != result["hits"])
        or trace["verification"] != "PENDING"
    ):
        raise ValueError("ranked changed label, proposals or verification")
    if trace["changed"]:
        hit = result["hits"][0]
        chosen = enc.candidates(base)[trace["chosen"]]
        if (
            trace["previous_hit"] != base["hits"][0]
            or chosen[2] != hit["box"]
            or chosen[4]["id"] != hit["id"]
            or hit["rank_score"] != base["hits"][0]["rank_score"]
        ):
            raise ValueError("inadmissible box")
    return metrics(p, base, result) | {
        "changed": trace["changed"],
        "control": metrics(p, base, control)["after"],
        "vs_control": control["hits"] != result["hits"],
    }


def report(rows):
    def compare(group):
        a = summary(group)
        b = summary(
            [r | {"before": r["control"], "changed": r["vs_control"]} for r in group]
        )
        return a | {
            "opportunities": sum(r["name"] and r["expanded"] for r in group),
            "vs_hypotheses": {
                k: b[k] for k in ("before", "changed", "gains", "losses", "delta_pp95")
            },
        }

    return compare(rows) | {
        "by_label": {
            k: compare([r for r in rows if r["label"] == k])
            for k in sorted({r["label"] for r in rows})
        },
        "small": compare([r for r in rows if r["small"]])
        if any(r["small"] for r in rows)
        else None,
    }


def prepare(args):
    args.panel = "new"
    base_hash, seen, plan, history = load_plan(args)
    ids = set(history)
    sources = {e["sha256"] for e in history.values()}
    expected = json.loads(rank.WEIGHTS.read_bytes())["sources"]
    for folder in (
        args.recurrent / "fresh",
        args.recurrent / "reserve2",
        args.recurrent / "new",
        args.hypotheses / "2",
        args.hypotheses / "complete3",
        *args.exclude,
    ):
        raw = (folder / "raw.jsonl").read_bytes()
        if digest(raw) != json.loads((folder / "report.json").read_bytes())[
            "raw"
        ] or digest(raw) != expected.get(folder.name, digest(raw)):
            raise ValueError("invalid historical panel")
        for row in map(json.loads, raw.splitlines()):
            seen.add(row["decoded"])
            ids.add(row["photo"]["id"])
            sources.add(row["sha256"])
    if ids.intersection(p["id"] for p in plan):
        raise ValueError("already seen")
    return base_hash, seen, sources, plan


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
            "control": enc.SHA256,
            "plan": plan,
        },
    )
    rows, times = [], []
    raw = args.out / "raw.jsonl"
    checked = set()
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
                    base, control, result, seconds = await asyncio.wrap_future(job)
                    source = digest(data)
                    if source in sources:
                        raise ValueError("duplicate JPEG")
                    sources.add(source)
                    changed = result["ranked"]["changed"]
                    with pixels(data) as path:
                        sha, im = visual.load(path, None)
                        check_pixels(im, p, seen)
                        if changed not in checked:
                            actual = await call(
                                "recall",
                                image_path=path,
                                selector="ranked",
                                locator="multiscale",
                            )
                            if any(
                                actual[k] != result[k]
                                for k in ("hits", "regions", "ranked", "status")
                            ):
                                raise ValueError("MCP mismatch")
                            checked.add(changed)
                    score = measure(p, base, control, result)
                    save(
                        out,
                        {
                            "photo": p,
                            "decoded": sha,
                            "sha256": source,
                            "base": base,
                            "control": control,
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
        "median_ms": np.round(np.median(times, axis=0) * 1000, 2).tolist(),
        "mcp_checked": sorted(checked),
    }
    write(args.out / "report.json", info)
    print(
        info["before"],
        info["vs_hypotheses"]["before"],
        info["after"],
        info["gains"],
        info["losses"],
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "history", "recurrent", "hypotheses", "out", "plan"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    asyncio.run(run(parser.parse_args()))
