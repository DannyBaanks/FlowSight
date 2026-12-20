"""Blind proposals before labels, then evaluate lessons via the real stdio MCP."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import urllib.request
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowsight_relations import iou

MANIFEST = Path(__file__).with_name("coco100.json")
URL = "https://huggingface.co/datasets/merve/coco/resolve/9e50abcdc1361852f34841af4939cbcd2d37c92f/val2017/"


def fetch(data):
    data.mkdir(parents=True, exist_ok=True)
    for row in json.loads(MANIFEST.read_bytes()):
        file = data / f"{row['id']:012d}.jpg"
        if not file.exists():
            with urllib.request.urlopen(URL + file.name, timeout=60) as src:
                content = src.read(4000000)
            if digest(content) != row["sha256"]:
                raise ValueError(file.name)
            with file.open("xb") as fp:
                fp.write(content)
    path = data / "manifest.json"
    if not path.exists():
        with path.open("xb") as out:
            out.write(MANIFEST.read_bytes())
    print("verified", len(read_rows(data)), "COCO val2017 photos")


def digest(data):
    return hashlib.sha256(data).hexdigest()


@asynccontextmanager
async def client(memory):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OPENCV_FOR_THREADS_NUM="2")
    if memory is not None:
        env["FLOWSIGHT_VISUAL_DIR"] = str(memory.resolve())
    params = StdioServerParameters(
        command=sys.executable, args=["-B", str(ROOT / "flowsight_mcp.py")], env=env
    )
    async with (
        stdio_client(params) as (reader, writer),
        ClientSession(reader, writer) as session,
    ):
        await session.initialize()
        tools = {t.name for t in (await session.list_tools()).tools}
        assert all(
            "visual_" + n in tools
            for n in ["teach", "recall", "verify", "reject", "history", "forget"]
        )

        async def call(tool, **kwargs):
            res = await session.call_tool("visual_" + tool, kwargs)
            raw = res.content[0].text
            if getattr(
                res, "is_error", getattr(res, "isError", False)
            ) or raw.startswith("DENY"):
                raise RuntimeError(raw)
            return json.loads(raw)

        yield call


def save(fp, data):
    print(json.dumps(data, ensure_ascii=False, sort_keys=True), file=fp, flush=True)


async def blind(args, call):
    # This pass never loads the manifest, training labels or reference boxes.
    photos = sorted(args.data.glob("[0-9]" * 12 + ".jpg"))
    if len(photos) != 100:
        raise ValueError("expected 100 photos")
    with (args.out / "blind.jsonl").open("x") as fp:
        for j, path in enumerate(photos):
            res = await call(
                "recall", image_path=str(path), propose_only=True, locator="baseline"
            )
            if res["status"] != "PROPOSALS" or res["hits"]:
                raise ValueError("non-blind output")
            save(
                fp,
                {
                    "id": int(path.stem),
                    "sha256": digest(path.read_bytes()),
                    "regions": res["regions"],
                },
            )
            if j % 10 == 9:
                print("blind", j + 1, flush=True)
    print("blind_sha256", digest((args.out / "blind.jsonl").read_bytes()))


def read_rows(data):
    if (data / "manifest.json").read_bytes() != MANIFEST.read_bytes():
        raise ValueError("unexpected COCO manifest")
    rows = json.loads((data / "manifest.json").read_text())
    if (
        len({r["id"] for r in rows}) != 100
        or len({r["sha256"] for r in rows}) != 100
        or len(rows) != 100
    ):
        raise ValueError("expected 100 distinct images")
    for r in rows:
        path = data / f"{r['id']:012d}.jpg"
        if digest(path.read_bytes()) != r["sha256"]:
            raise ValueError("photo hash mismatch")
        r["image_path"] = str(path)
    return rows


async def teach(call, r):
    return await call(
        "teach",
        image_path=r["image_path"],
        label=r["label"],
        box=r["box"],
        scene=r["box"] is None,
        confirmed=True,
        source=f"coco val2017 {r['id']}",
    )


def overlap(box, refs):
    return max((iou(box, r) for r in refs), default=0)


async def evaluate(args, call):
    raw = (args.out / "blind.jsonl").read_bytes()
    blind_rows = {r["id"]: r for r in map(json.loads, raw.splitlines())}
    rows = read_rows(args.data)
    groups = {}
    tests = []
    stats = Counter()
    for r in rows:
        b = blind_rows[r["id"]]
        if b["sha256"] != r["sha256"]:
            raise ValueError("blind photo mismatch")
        if r["box"]:
            stats["objects"] += 1
            for n in (1, 5, 10):
                stats[f"blind_top{n}"] += int(
                    any(overlap(p, r["boxes"]) >= 0.5 for p in b["regions"][:n])
                )
        if r["split"] == "teach":
            groups.setdefault(r["label"], []).append(r)
        elif r["split"] == "test":
            tests.append(r)
    if (
        len(groups) != 10
        or any(len(v) != 4 for v in groups.values())
        or len(tests) != 60
    ):
        raise ValueError("invalid partition")
    print(dict(stats), flush=True)
    if await call("history"):
        raise ValueError("evaluation needs empty memory")
    with (args.out / "trials.jsonl").open("x") as fp:
        for stage, part in [(1, slice(0, 1)), (4, slice(1, 4))]:
            for group in groups.values():
                for r in group[part]:
                    receipt = await teach(call, r)
                    if receipt["status"] != "TAUGHT":
                        raise ValueError(receipt)
                    save(fp, {"id": r["id"], "receipt": receipt})
            counts = Counter()
            for i, r in enumerate(tests):
                # No reference coordinates, question, label or prompt in the first call.
                res = await call(
                    "recall", image_path=r["image_path"], locator="baseline"
                )
                if res["regions"] != blind_rows[r["id"]]["regions"]:
                    raise ValueError("proposal drift")
                hits = res["hits"]
                if any(h["same_image"] for h in hits):
                    raise ValueError("train/test leakage")
                correct = bool(hits and hits[0]["label"] == r["label"])
                counts["n"] += 1
                counts["top1"] += int(correct)
                counts["top3"] += int(any(h["label"] == r["label"] for h in hits))
                counts["abstain"] += int(not hits)
                trial = {
                    "stage": stage,
                    "id": r["id"],
                    "target": r["label"],
                    "response": res,
                }
                if r["box"]:
                    counts["objects"] += 1
                    counts["name"] += int(correct)
                    counts["joint"] += int(
                        correct and overlap(hits[0]["box"], r["boxes"]) >= 0.5
                    )
                    counts["proposed"] += int(
                        any(overlap(p, r["boxes"]) >= 0.5 for p in res["regions"])
                    )
                    crop = await call(
                        "recall", image_path=r["image_path"], box=r["box"]
                    )
                    trial["crop"] = crop
                    counts["crop"] += int(
                        bool(crop["hits"] and crop["hits"][0]["label"] == r["label"])
                    )
                else:
                    counts["scenes"] += 1
                    counts["scene_name"] += int(correct)
                save(fp, trial)
                if i % 10 == 9:
                    print("examples", stage, "evaluated", i + 1, flush=True)
            print(dict(counts), flush=True)
            stats.update({f"stage{stage}_{k}": v for k, v in counts.items()})
    with (args.out / "scores.json").open("x") as fp:
        save(
            fp,
            {
                "stats": stats,
                "blind_sha256": digest(raw),
                "manifest_sha256": digest((args.data / "manifest.json").read_bytes()),
            },
        )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "blind", "evaluate", "seed"])
    parser.add_argument(
        "--data", type=Path, default=ROOT / "reports/pixels-local/birds"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--memory", type=Path)
    args = parser.parse_args()
    args.data = args.data.resolve()
    if args.action == "fetch":
        fetch(args.data)
        return
    if args.action == "seed":
        counts = Counter()
        async with client(args.memory) as call:
            for row in read_rows(args.data):
                if row["split"] == "teach":
                    receipt = await teach(call, row)
                    counts[receipt["status"]] += 1
        print(dict(counts))
        return
    if not args.memory or not args.out:
        parser.error("--out and --memory required for evaluation")
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.memory / "memory.sqlite").exists():
        raise ValueError("use a fresh evaluation memory")
    async with client(args.memory) as call:
        if args.action == "blind":
            await blind(args, call)
        else:
            await evaluate(args, call)


if __name__ == "__main__":
    asyncio.run(main())
