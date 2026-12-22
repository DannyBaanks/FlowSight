"""Offline review of one concrete localization. Never grants permission to teach."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from flowsight_relations import iou


@dataclass(frozen=True)
class Source:
    origins: frozenset[str]
    method: str


@dataclass(frozen=True)
class Review:
    claim: str
    source: str
    agrees: bool


def claim_key(decoded, label, box):
    """Bind review to decoded pixels, exact label, coordinates and match contract."""
    if (
        len(decoded) != 64
        or len(bytes.fromhex(decoded)) != 32
        or not label
        or len(box) != 4
        or any(type(x) != int or x < 0 for x in box)
        or min(box[2:]) <= 0
    ):
        raise ValueError("invalid localization")
    data = json.dumps(["object-iou50-v1", decoded, label, box], separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def adjudicate(claim, reviews, registry):
    """Host supplies trusted provenance separately. Abstention means no review."""
    supporting = set()
    opposing = set()
    excluded = set()
    for review in reviews:
        origin = registry.get(review.source)
        if (
            review.claim != claim
            or not origin
            or not origin.origins
            or not all(origin.origins)
            or not origin.method
            or type(review.agrees) != bool
        ):
            excluded.add(review.source)
            continue
        (supporting if review.agrees else opposing).add(review.source)
    pairs = []
    for a, b in combinations(sorted(supporting), 2):
        left, right = registry[a], registry[b]
        if left.method != right.method and left.origins.isdisjoint(right.origins):
            pairs.append([a, b])
    state = "CONFLICT" if opposing else "CORROBORATED" if pairs else "PENDING"
    return {
        "claim": claim,
        "state": state,
        "pairs": pairs,
        "supporting": sorted(supporting),
        "opposing": sorted(opposing),
        "excluded": sorted(excluded),
    }


def inspect(row):
    p = row["photo"]
    hit = next(iter(row["result"]["hits"]), None)
    if not hit or hit["scene"]:
        return {"state": "NO_OBJECT"}
    claim = claim_key(row["decoded"], hit["label"], hit["box"])
    # Only one target class is annotated here. Missing matches are not rejections.
    matched = hit["label"] == p["label"] and any(
        iou(hit["box"], b) >= 0.5 for b in p["boxes"]
    )
    if matched != row["metrics"]["after"]:
        raise ValueError("inconsistent reference score")
    registry = {"coco": Source(frozenset({"coco2017"}), "annotation")}
    reviews = [Review(claim, "coco", True)] if matched else []
    receipt = adjudicate(claim, reviews, registry)
    # Negative control. A second reader of the same record is not a new source.
    registry["reader"] = Source(frozenset({"coco2017"}), "second_reader")
    copied = reviews + [Review(claim, "reader", True)] if matched else reviews
    if adjudicate(claim, copied, registry)["state"] != receipt["state"]:
        raise ValueError("duplicate source changed verification")
    return receipt | {"matched": matched, "copied_control": matched}


def run(folders, out):
    counts = Counter()
    with out.open("x") as stream:
        for folder in folders:
            raw = (folder / "raw.jsonl").read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha != json.loads((folder / "report.json").read_bytes())["raw"]:
                raise ValueError("modified predictions")
            for row in map(json.loads, raw.splitlines()):
                receipt = inspect(row)
                counts[receipt["state"]] += 1
                counts["copied_control"] += int(receipt.get("copied_control", False))
                print(
                    json.dumps(
                        receipt | {"photo": row["photo"]["id"], "panel": sha},
                        sort_keys=True,
                    ),
                    file=stream,
                )
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.folders, args.out)
