"""Create an offline, image-linked inspector for a completed COCO run."""

import argparse
import json
import os
from pathlib import Path

from visual_eval import digest, read_rows


def build(data, run):
    rows = read_rows(data)
    scores = json.loads((run / "scores.json").read_bytes())
    raw = (run / "blind.jsonl").read_bytes()
    if (
        digest(raw) != scores["blind_sha256"]
        or digest((data / "manifest.json").read_bytes()) != scores["manifest_sha256"]
    ):
        raise ValueError("report inputs changed")
    regions = {r["id"]: r["regions"] for r in map(json.loads, raw.splitlines())}
    for row in rows:
        row["image"] = os.path.relpath(row.pop("image_path"), run).replace(os.sep, "/")
        row["regions"] = regions[row["id"]]
    index = {row["id"]: row for row in rows}
    for t in map(json.loads, (run / "trials.jsonl").read_text().splitlines()):
        if "stage" in t:
            index[t["id"]][str(t["stage"])] = {
                "hits": t["response"]["hits"],
                "crop": t.get("crop", {}).get("hits", []),
            }
    content = json.dumps([scores["stats"], rows], ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).with_name("visual_report.html").read_text()
    with (run / "index.html").open("x") as f:
        f.write(template.replace("/*DATA*/", content))
    print("report", len(index), "photos", run / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports/pixels-local/birds",
    )
    a = parser.parse_args()
    build(a.data, a.run)
