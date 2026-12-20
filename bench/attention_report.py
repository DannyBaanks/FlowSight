"""Offline side-by-side inspection of attention changes and blind teacher boxes."""

import argparse
import json
import os
from pathlib import Path

from PIL import Image
from visual_eval import ROOT, digest, overlap, read_rows


def build(run, data):
    rows = {r["id"]: r for r in read_rows(data)}
    scores = json.loads((run / "scores.json").read_bytes())
    if scores["manifest"] != digest((data / "manifest.json").read_bytes()):
        raise ValueError("dataset changed")
    entries = {}

    def get(key):
        if key not in entries:
            r = rows[key]
            path = Path(r["image_path"])
            with Image.open(path) as im:
                size = im.size
            entries[key] = {
                "id": key,
                "label": r["label"],
                "refs": r["boxes"],
                "size": size,
                "image": Path(os.path.relpath(path, run)).as_posix(),
                "views": {},
            }
        return entries[key]

    for group in ("main", "teachers", "control"):
        if not (run / (group + ".jsonl")).exists():
            continue
        with (run / (group + ".jsonl")).open() as fp:
            for t in map(json.loads, fp):
                if "response" not in t:
                    continue
                entry = get(t["id"])
                name = t["mode"] if group == "main" else group
                res = t["response"]
                entry["views"][name] = {
                    "best": next(iter(res["hits"]), None),
                    "regions": res["regions"],
                }
    with (run / "comparisons.jsonl").open() as fp:
        for t in map(json.loads, fp):
            entry = get(t["id"])
            entry["models"] = list(t["models"].items())
            entry["original"] = t["baseline"]
            entry["accepted"] = bool(t["consensus"])
    for row in entries.values():
        if "models" in row:
            row["kind"] = "native"
        elif not row["refs"]:
            row["kind"] = "scene"
        else:

            def joint(mode, row=row):
                top = row["views"][mode]["best"]
                return bool(
                    top
                    and top["label"] == row["label"]
                    and overlap(top["box"], row["refs"]) >= 0.5
                )

            a, b = joint("baseline"), joint("learned")
            row["kind"] = "gain" if b and not a else "lost" if a and not b else "same"
    payload = json.dumps([scores, list(entries.values())], ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    with (run / "index.html").open("x") as f:
        f.write(
            Path(__file__)
            .with_suffix(".html")
            .read_text()
            .replace("/*PAYLOAD*/", payload)
        )
    print("report", len(entries), "photos", run / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--data", type=Path, default=ROOT / "reports/pixels-local/birds"
    )
    args = parser.parse_args()
    build(args.run, args.data)
