"""Paired local MCP evaluation. Only verified public COCO JPEGs are downloaded."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from visual_eval import client, digest, save
from visual_hour import (
    LABELS,
    SCENES,
    aggregate,
    metrics,
    photo,
    pixels,
    transitions,
    utc,
)

import flowsight_memory as visual
import flowsight_selection as selection


def partition(control, fresh):
    ids, hashes = set(), set()
    for group in (control, fresh):
        if not group or not any(row["box"] for row in group):
            raise ValueError("each panel needs object annotations")
        for r in group:
            if (
                r["id"] in ids
                or r["sha256"] in hashes
                or r["label"] not in LABELS.values()
                or (bool(r["box"]) != bool(r["boxes"]))
                or (bool(r["box"]) == (r["label"] in SCENES))
            ):
                raise ValueError("duplicate photo or invalid annotation")
            ids.add(r["id"])
            hashes.add(r["sha256"])


def snapshot(root):
    visual.check_private_location(root)
    file = root / "memory.sqlite"
    if not file.is_file() or (os.name == "posix" and file.stat().st_mode & 0o077):
        raise ValueError("expected a private memory snapshot")
    if any(Path(str(file) + suffix).exists() for suffix in ("-wal", "-journal")):
        raise ValueError("use a closed snapshot")
    with closing(
        sqlite3.connect(file.absolute().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        known = {r[0] for r in db.execute("SELECT sha FROM lessons")}
    return digest(file.read_bytes()), known


def decision(reports):
    """Protect every prior correct name, joint hit and top-ten discovery by ID."""
    lost = set()
    gained = set()
    for part in ("control", "fresh"):
        change = reports[part]["changes"]
        for mode, key in (("both", "name"), ("both", "joint"), ("attention", "any10")):
            lost.update(change[mode][key]["lost"])
        gained.update(change["both"]["joint"]["gain"])
    return {
        "status": "REJECTED" if lost else "APPROVED" if gained else "UNCHANGED",
        "lost_ids": sorted(lost),
        "new_joint_ids": sorted(gained),
    }


def promote(source, destination, report):
    """Export a validated copy only. Never modify the candidate or serving database."""
    if (
        report["version"] != selection.VERSION
        or decision(report)["status"] != "APPROVED"
    ):
        raise ValueError("not approved")
    data = (source / "memory.sqlite").read_bytes()
    if digest(data) != report["candidate_sha256"]:
        raise ValueError("candidate changed")
    visual.check_private_location(destination)
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    target = destination / "memory.sqlite"
    with target.open("xb") as fp:
        os.fchmod(fp.fileno(), 0o600)
        fp.write(data)
    with closing(sqlite3.connect(target)) as db, db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute(
            "CREATE TABLE IF NOT EXISTS selection_policy(version TEXT PRIMARY KEY, receipt TEXT)"
        )
        db.execute(
            "INSERT OR REPLACE INTO selection_policy VALUES(?,?)",
            (selection.VERSION, json.dumps(report, sort_keys=True)),
        )


def inspect(row, result):
    return {
        "id": row["id"],
        "label": row["label"],
        "metrics": {mode: metrics(row, result, mode) for mode in ("both", "attention")},
    }


def fetch(row):
    for attempt in range(3):
        try:
            return photo(row)
        except (OSError, TimeoutError):
            if attempt == 2:
                raise


async def panel(rows, old, new, known, same, output, seen):
    before, after = [], []
    with output.open("x") as fp, ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(rows), 10):
            batch = rows[start : start + 10]
            for row, raw in zip(batch, pool.map(fetch, batch)):
                with pixels(raw) as path:
                    image_sha, _ = visual.load(path, None)
                    if image_sha in seen or image_sha in known:
                        raise ValueError("duplicate or training photo in panel")
                    seen.add(image_sha)
                    a = await old(
                        "recall", image_path=path, locator="learned", selector="auto"
                    )
                    b = await new(
                        "recall", image_path=path, locator="learned", selector="context"
                    )
                if same and (
                    a["regions"] != b["regions"]
                    or [h["label"] for h in a["hits"]]
                    != [h["label"] for h in b["hits"]]
                ):
                    raise ValueError("first stage changed")
                before.append(inspect(row, a))
                after.append(inspect(row, b))
                save(fp, {"photo": row, "decoded": image_sha, "before": a, "after": b})
            print(utc(), output.stem, len(before), flush=True)
    return {
        "before": aggregate(before),
        "after": aggregate(after),
        "changes": transitions(before, after),
        "sha256": digest(output.read_bytes()),
    }


async def run(args):
    os.umask(0o077)
    groups = {
        key: json.loads(getattr(args, key).read_bytes()) for key in ("control", "fresh")
    }
    partition(**groups)
    if args.promote_to:
        visual.check_private_location(args.promote_to)
        if args.promote_to.exists():
            raise FileExistsError(args.promote_to)
    reference = args.reference or args.memory
    base, old_ids = snapshot(reference)
    candidate, new_ids = snapshot(args.memory)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    report = {
        "started": utc(),
        "python": sys.version,
        "command": sys.argv,
        "version": selection.VERSION,
        "reference_sha256": base,
        "candidate_sha256": candidate,
    }
    seen = set()
    async with client(reference) as old, client(args.memory) as new:
        for part, rows in groups.items():
            report[part] = await panel(
                rows,
                old,
                new,
                old_ids | new_ids,
                base == candidate,
                args.out / (part + ".jsonl"),
                seen,
            )
            for stage in ("before", "after"):
                print(part, stage, report[part][stage]["total"], flush=True)
    if snapshot(reference)[0] != base or snapshot(args.memory)[0] != candidate:
        raise ValueError("memory changed during evaluation")
    report.update(decision(report), finished=utc())
    if args.promote_to and report["status"] == "APPROVED":
        promote(args.memory, args.promote_to, report)
        report["published_sha256"] = snapshot(args.promote_to)[0]
    with (args.out / "report.json").open("x") as fp:
        save(fp, report)
    print(json.dumps(decision(report)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("control", "fresh", "memory", "out", "reference", "promote-to"):
        parser.add_argument(
            "--" + flag, type=Path, required=flag not in ("reference", "promote-to")
        )
    asyncio.run(run(parser.parse_args()))
