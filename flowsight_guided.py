"""Second look at already proposed boxes, conditioned on the Parts-2 prediction."""

import numpy as np

import flowsight_parts as parts
from flowsight_selection import activation_overlap

VERSION = "guided-2"
SHUFFLE_SEED = 1220
MIN_GAIN = 0.15
MIN_ACTIVATION = 0.08
MIN_APPEARANCE = 0.03


def score(row, mode="guided"):
    # Subtract typical coherence so disabling edges keeps the scale comparable.
    agreement = {
        "guided": row["coherence"],
        "appearance": 0.2,
        "shuffled": row.get("shuffled"),
    }[mode]
    return (
        0.5 * row["similarity"]
        + row["activation"]
        + row["appearance"] * (0.8 + 2 * (agreement - 0.2))
    )


def choose(rows, previous, mode="guided"):
    """Replay the same substitution rule for the two experimental controls."""
    by_id = {r["index"]: r for r in rows}
    if previous not in by_id:
        return previous, "outside", 0.0
    ranked = sorted(rows, key=lambda r: -score(r, mode))
    top = ranked[0]
    gain = score(top, mode) - score(by_id[previous], mode)
    if top["index"] == previous or gain <= MIN_GAIN:
        return previous, "keep", gain
    if len(ranked) > 1 and score(top, mode) - score(ranked[1], mode) <= 0.01:
        return previous, "tie", gain
    if top["support"] < 4 or top["appearance"] < 0.1:
        return previous, "weak", gain
    # A highly salient detail can outscore a complete object. Require
    # independent support on the photo and inside the proposed crop.
    old = by_id[previous]
    if (
        top["activation"] - old["activation"] < MIN_ACTIVATION
        or top["appearance"] - old["appearance"] < MIN_APPEARANCE
    ):
        return previous, "unconfirmed", gain
    return top["index"], "replace", gain


def measure(records, label, size, spatial, grids, regions, candidates, details):
    graphs, common, background = parts.fit(records)
    if label not in graphs:
        return []
    # Fit common foreground/background using all classes, and query only the
    # recognized class. Do not allow a better graph of another class to vote.
    model = ({label: graphs[label]}, common, background)
    nodes = graphs[label][0]
    direction = parts.unit(nodes.mean(axis=0))
    activation = activation_overlap(regions, size, spatial, direction)
    rows = []
    for i, box in enumerate(regions):
        if i not in candidates:
            continue  # Preserve the similarity and negative-example vetoes.
        cells = parts.decode(parts.encode(grids[i]))
        match = parts.match(model, cells)
        graph = match[0] if match else {}
        row = {
            "index": i,
            "id": candidates[i]["id"],
            "similarity": round(candidates[i]["similarity"], 6),
            "activation": round(float(activation[i]), 6),
            "appearance": round(graph.get("appearance", 0.0), 6),
            "coherence": round(graph.get("coherence", 0.0), 6),
            "support": len(graph.get("nodes", [])),
            "mirror": graph.get("mirror", False),
        }
        row["score"] = round(score(row), 6)
        if details:
            # Same activations, fixed permutation. Only the displacement
            # evidence enters the shuffled control, never a changed label.
            order = np.random.default_rng(SHUFFLE_SEED).permutation(parts.COUNT)
            shuffled = parts.match(model, cells[order])
            row["shuffled"] = round(shuffled[0]["coherence"] if shuffled else 0.0, 6)
            row["graph"] = graph | {
                "foreground": parts.foreground(model, cells).round(4).tolist()
            }
        rows.append(row)
    return rows


def review(
    hits, records, size, spatial, grids, regions, alternatives, same, details=False
):
    trace = {"version": VERSION, "changed": False}
    if same or not hits or hits[0]["scene"]:
        return hits, trace | {"reason": "same_image" if same else "no_object"}
    old = hits[0]
    label = old["label"]
    if old["box"] not in regions:
        return hits, trace | {"reason": "outside"}
    previous = regions.index(old["box"])
    candidates = alternatives[label][1]
    rows = measure(records, label, size, spatial, grids, regions, candidates, details)
    if not rows:
        return hits, trace | {"reason": "need_examples"}
    index, reason, gain = choose(rows, previous)
    trace.update(
        label=label,
        previous=previous,
        chosen=index,
        reason=reason,
        margin=round(gain, 6),
        candidates=rows,
        changed=index != previous,
    )
    if index == previous:
        return hits, trace
    candidate = candidates[index]
    hit = candidate | {
        "similarity": round(candidate["similarity"], 4),
        "rank_score": old["rank_score"],
    }
    return [hit, *hits[1:]], trace
