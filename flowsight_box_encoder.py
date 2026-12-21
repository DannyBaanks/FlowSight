"""Shared region encoder for scoring existing, admissible Recurrent-3 boxes."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from flowsight_relations import iou

VERSION = "box-encoder-1"
HIDDEN = 12
FIELDS = (
    "similarity",
    "activation",
    "appearance",
    "coherence",
    "support",
    "log_area",
    "aspect",
    "elongation",
    "center_x",
    "center_y",
    "similarity_gap",
    "activation_gap",
    "appearance_gap",
    "coherence_gap",
    "neighbors",
    "visual_consensus",
    "attention_consensus",
    "part_consensus",
    "context_scale",
    "overlap_with_best",
    "additional",
    "zoom",
)
WEIGHTS = Path(__file__).with_name("flowsight_box_encoder.json")
SHA256 = "726a8016ecf0b9a2933534ba518c74097ac01e09cb2a9d5748df7e003c4e8bb0"


def candidates(result):
    """Use the gated trace, not every region. No label or reference coordinates."""
    if (
        not result["hits"]
        or result["hits"][0]["scene"]
        or result["hits"][0]["same_image"]
    ):
        return []
    recurrent = result["recurrent"]
    rows = []
    for group, boxes in (
        ("guided", result["regions"]),
        ("recurrent", [p["box"] for p in recurrent["proposals"]]),
    ):
        for row in result[group].get("candidates", []):
            index = row["index"]
            scale = (
                recurrent["proposals"][index]["scale"] if group == "recurrent" else 0
            )
            rows.append((group, index, boxes[index], scale, row))
    return rows


def features(rows, size):
    """Each row is encoded relative to the whole competing set in this photo."""
    width, height = size
    boxes = [r[2] for r in rows]
    x, y, w, h = np.array(boxes, dtype=float).T
    signals = np.array([[r[4][k] for k in FIELDS[:4]] for r in rows])
    gaps = signals - signals.max(axis=0)
    area = np.log(w * h / (width * height))
    aspect = np.log(w / h)
    overlap = np.array([[iou(a, b) for b in boxes] for a in boxes])
    np.fill_diagonal(overlap, 0)
    votes = np.exp(gaps[:, :3] / np.array([0.04, 0.08, 0.08]))
    consensus = overlap @ votes / votes.sum(axis=0)
    # Measure how large each candidate is relative to other supported boxes.
    context = area - np.average(area, weights=votes[:, 0])
    best = gaps[:, 0] == 0
    result = np.column_stack(
        (
            signals,
            [r[4]["support"] / 9 for r in rows],
            area,
            aspect,
            np.abs(aspect),
            np.abs((2 * x + w) / width - 1),
            np.abs((2 * y + h) / height - 1),
            gaps,
            overlap.mean(axis=1),
            consensus,
            context,
            overlap[:, best].mean(axis=1),
            [r[0] == "recurrent" for r in rows],
            [r[3] > 0 for r in rows],
        )
    )
    if result.shape != (len(rows), len(FIELDS)) or not np.isfinite(result).all():
        raise ValueError("invalid box descriptors")
    return result


def unpack(data):
    if data["version"] != VERSION or data["features"] != list(FIELDS):
        raise ValueError("incompatible box encoder")
    n = len(FIELDS)
    arrays = []
    for key, shape in (
        ("mean", (n,)),
        ("scale", (n,)),
        ("weight", (n, HIDDEN)),
        ("bias", (HIDDEN,)),
        ("head", (HIDDEN,)),
        ("offset", (1,)),
    ):
        a = np.array(data[key], dtype=np.float64)
        if (
            a.shape != shape
            or not np.isfinite(a).all()
            or (key == "scale" and (a <= 0).any())
        ):
            raise ValueError("invalid box encoder weights")
        a.setflags(write=False)
        arrays.append(a)
    return tuple(arrays)


@lru_cache(maxsize=1)
def model():
    raw = WEIGHTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("box encoder checksum mismatch")
    data = json.loads(raw)
    return unpack(data), tuple(tuple(r) for r in data["calibration"])


def logits(x, params):
    mean, scale, weight, bias, head, offset = params
    z = np.clip((x - mean) / scale, -4, 4)
    hidden = np.tanh(z @ weight + bias)
    return hidden @ head + offset


def select(scores, previous, margin):
    order = np.argsort(-scores, kind="stable")
    top = int(order[0])
    if top == previous or scores[top] - scores[previous] <= margin:
        return previous, "keep"
    if len(order) > 1 and scores[top] - scores[order[1]] <= 0.05:
        return previous, "tie"
    return top, "replace"


def cell(x, scores, old, pick):
    """ASCH-style disagreement bins. Attention and encoder share the same pixels."""
    gap = scores[pick] - scores[old]
    return 2 * int(np.searchsorted([0.5, 1.0], gap)) + int(x[pick, 1] > x[old, 1])


def decide(x, scores, old, calibration):
    pick, reason = select(scores, old, 0)
    trace = {"reason": reason, "challenger": pick, "incumbent": old}
    if pick == old:
        return old, trace
    key = cell(x, scores, old, pick)
    n, gains, losses = calibration[key]
    # One observation per held-out photo. Equal prior mass for gain and loss.
    value = (gains - losses) / (n + 2)
    change = n >= 12 and value > 0.05
    return (pick if change else old), trace | {
        "reason": "replace" if change else "insufficient_gain",
        "cell": key,
        "calibration": {"photos": n, "gains": gains, "losses": losses},
        "estimated_gain": round(value, 6),
    }


def review(result, size, alternatives, extras, *, ranker=None):
    trace = {
        "version": ranker.VERSION if ranker else VERSION,
        "changed": False,
        "verification": "PENDING",
    }
    rows = candidates(result)
    if len(rows) < 2:
        return trace | {"reason": "no_contest"}
    hit = result["hits"][0]
    old = next(
        (
            i
            for i, r in enumerate(rows)
            if r[2] == hit["box"] and r[4]["id"] == hit["id"]
        ),
        None,
    )
    if old is None:
        return trace | {"reason": "outside"}
    x = features(rows, size)
    if ranker:
        scores, pick, decision = ranker.decide(x, hit["label"], old)
        if scores is None:
            return trace | decision
        if pick != old:
            trace["previous_hit"] = hit
    else:
        params, calibration = model()
        scores = logits(x, params)
        pick, decision = decide(x, scores, old, calibration)
    trace.update(
        decision,
        chosen=pick,
        changed=pick != old,
        candidates=[
            {"stage": r[0], "index": r[1], "logit": round(float(s), 6)}
            for r, s in zip(rows, scores, strict=True)
        ],
    )
    if pick != old:
        stage, index, box, _, evidence = rows[pick]
        pool = extras if stage == "recurrent" else alternatives[hit["label"]][1]
        winner = pool[index]
        if (
            winner["box"] != box
            or winner["id"] != evidence["id"]
            or winner["label"] != hit["label"]
            or winner["scene"]
            or winner["same_image"]
        ):
            raise ValueError("inconsistent hypothesis")
        result["hits"][0] = winner | {
            "similarity": round(winner["similarity"], 4),
            "rank_score": hit["rank_score"],
        }
    return trace
