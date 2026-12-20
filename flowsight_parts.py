"""Sparse visual part graphs in object-relative coordinates, with explicit background."""

from __future__ import annotations

import numpy as np

VERSION = "parts-1"  # stored maps
POLICY = "parts-2"
SIDE = 7
COUNT = SIDE**2
WIDTH = 1280


def mask_cells(mask):
    """Accept a confirmed 7x7 occupancy map, row-major, in crop coordinates."""
    if (
        not isinstance(mask, list)
        or len(mask) != COUNT
        or any(type(x) is not int or not 0 <= x <= 100 for x in mask)
        or max(mask) < 50
    ):
        raise ValueError(
            "part_mask requires 49 integer percentages and an occupied cell"
        )
    return bytes(mask)


def encode(grid):
    if grid.shape != (WIDTH, SIDE, SIDE) or not np.isfinite(grid).all():
        raise ValueError("invalid part feature map")
    # MobileNet ReLU features are nonnegative. No raw photo or filename is stored.
    cells = grid.reshape(WIDTH, COUNT).T
    unit = cells / np.maximum(np.linalg.norm(cells, axis=1, keepdims=True), 1e-7)
    return np.rint(np.clip(unit, 0, 1) * 255).astype(np.uint8).tobytes()


def store(db, lesson, packed, mask):
    db.execute("""CREATE TABLE IF NOT EXISTS part_maps(
        lesson INTEGER PRIMARY KEY, version TEXT NOT NULL, cells BLOB NOT NULL,
        occupancy BLOB NOT NULL)""")
    db.execute(
        "INSERT OR REPLACE INTO part_maps VALUES(?,?,?,?)",
        (lesson, VERSION, packed, mask),
    )


def available(db):
    return (
        db is not None
        and db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='part_maps'"
        ).fetchone()
        is not None
    )


def withdraw(db, lesson):
    if available(db):
        db.execute("DELETE FROM part_maps WHERE lesson=?", (lesson,))


# The graph has at most nine roles. Positions are relative to the object crop.
XY = np.indices((SIDE, SIDE))[::-1].reshape(2, -1).T.astype(np.float32)
ZONES = np.digitize(XY[:, 1], [2, 5]) * 3 + np.digitize(XY[:, 0], [2, 5])
POOL = np.eye(9, dtype=np.float32)[ZONES].T


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-7)


def decode(blob):
    if not isinstance(blob, bytes) or len(blob) != WIDTH * COUNT:
        raise ValueError("invalid part map")
    return unit(np.frombuffer(blob, np.uint8).reshape(COUNT, WIDTH).astype(np.float32))


def read(db, rows):
    if not available(db):
        raise ValueError("parts requires a snapshot with confirmed object masks")
    active = {r["id"]: r for r in rows if r["positive"] and not r["scene"]}
    # One vote per source. Bound the working set even on a full memory.
    records = []
    seen = set()
    for lesson, data, mask in db.execute(
        "SELECT lesson,cells,occupancy FROM part_maps WHERE version=? ORDER BY lesson DESC",
        (VERSION,),
    ):
        if lesson not in active:
            continue
        r = active[lesson]
        if r["sha"] in seen:
            continue
        if (
            not isinstance(mask, bytes)
            or len(mask) != COUNT
            or len(data) != COUNT * WIDTH
        ):
            raise ValueError("invalid part record")
        mask_cells(list(mask))
        records.append((r["id"], r["sha"], r["label"], data, mask))
        seen.add(r["sha"])
        if len(records) == 256:
            break
    if not records:
        raise ValueError("parts requires active object masks")
    return records


def fit(records):
    """Learn foreground prototypes, background and relative displacements per class."""
    labels = np.array([r[2] for r in records])
    if len({r[1] for r in records}) != len(records):
        raise ValueError("duplicate part source")
    cells = np.stack([decode(r[3]) for r in records])
    occupancy = np.array([list(r[4]) for r in records], np.float32) / 100
    # Each lesson contributes soft occupancy to a node. The edge statistics
    # use only photos where both endpoints are present.
    area = occupancy @ POOL.T
    weights = POOL[None] * occupancy[:, None] / np.maximum(area[:, :, None], 1e-6)
    positions = weights @ XY
    descriptors = weights @ cells
    visible = area >= POOL.sum(axis=1) * 0.30
    fg = (occupancy[:, None] @ cells)[:, 0]
    bg = ((1 - occupancy)[:, None] @ cells)[:, 0]
    common = fg.sum(axis=0) / max(occupancy.sum(), 1)
    background = bg.sum(axis=0) / max((1 - occupancy).sum(), 1)
    graphs = {}
    for label in sorted(set(labels)):
        take = labels == label
        n = int(take.sum())
        if n < 3:
            continue
        present = visible[take]
        count = present.sum(axis=0)
        mean = (descriptors[take] * present[:, :, None]).sum(axis=0) / np.maximum(
            count[:, None], 1
        )
        nodes = unit(mean - 0.65 * common - 0.35 * background).astype(np.float32)
        nodes[count < 2] = 0
        p = positions[take]
        joint = present[:, :, None] & present[:, None, :]
        freq = joint.sum(axis=0)
        shift = p[:, None, :, :] - p[:, :, None, :]
        denom = np.maximum(freq[:, :, None], 1)
        delta = (shift * joint[:, :, :, None]).sum(axis=0) / denom
        variance = (((shift - delta) ** 2) * joint[:, :, :, None]).sum(axis=0) / denom
        graphs[str(label)] = (
            nodes,
            np.triu(np.where(freq >= 2, freq / n, 0), 1),
            delta,
            variance,
            n,
        )
    return graphs, common, background


def foreground(model, cells):
    _, common, background = model
    return (cells - (common + background) * 0.5) @ unit(common - background)


def match(model, cells, visible=None):
    """Match distinct cells to nodes, allowing missing nodes and horizontal reflection."""
    from scipy.optimize import linear_sum_assignment

    graphs, common, _ = model
    if visible is None:
        visible = np.ones(COUNT, bool)
    if (
        cells.shape != (COUNT, WIDTH)
        or visible.shape != (COUNT,)
        or not np.isfinite(cells).all()
    ):
        raise ValueError("invalid query grid")
    available_ids = np.flatnonzero(visible)
    if len(available_ids) < 2:
        return []
    x = cells[available_ids]
    residual = unit(x - common)
    support = np.clip(foreground(model, x), -0.1, 0.1)
    evidence = []
    for label, (nodes, freq, delta, variance, n) in graphs.items():
        affinity = nodes @ residual.T + 0.20 * support
        affinity[~nodes.any(axis=1)] = 0
        # A dummy column per role permits abstaining instead of matching clutter.
        roles, cols = linear_sum_assignment(
            np.pad(affinity - 0.035, ((0, 0), (0, 9))), maximize=True
        )
        use = cols < len(x)
        roles, cols = roles[use], cols[use]
        if len(roles) < 2:
            continue
        ids = available_ids[cols]
        strength = affinity[roles, cols]
        u, v = np.nonzero(freq[np.ix_(roles, roles)])
        if not len(u):
            continue
        i, j = roles[u], roles[v]
        weights = freq[i, j] * np.minimum(strength[u], strength[v])
        observed = XY[ids[v]] - XY[ids[u]]

        error = observed[None] * np.array([[[1, 1]], [[-1, 1]]]) - delta[i, j]
        direct, flipped = np.exp(
            -0.5 * np.sum(error**2 / (1.0 + variance[i, j]), axis=2)
        )
        mirror = bool(weights @ flipped > weights @ direct)
        agreement = flipped if mirror else direct
        coherence = float(np.average(agreement, weights=weights))
        appearance = float(strength.sum() / 9)
        score = appearance * (0.5 + coherence)
        evidence.append(
            {
                "label": label,
                "score": score,
                "appearance": appearance,
                "coherence": coherence,
                "mirror": mirror,
                "examples": n,
                "nodes": [
                    [int(r), int(c), round(float(a), 4)]
                    for r, c, a in zip(roles, ids, strength)
                ],
                "edges": [
                    [int(a), int(b), round(float(f), 3), round(float(c), 3)]
                    for a, b, f, c in zip(i, j, freq[i, j], agreement)
                ],
                "missing": sorted(set(range(9)) - set(roles.tolist())),
            }
        )
    return sorted(evidence, key=lambda e: -e["score"])


def explain(model, grid, box):
    cells = decode(encode(grid))
    ranked = match(model, cells)
    if not ranked:
        return {"box": box, "label": None}
    best = ranked[0]
    return best | {
        "box": box,
        "margin": best["score"] - (ranked[1]["score"] if len(ranked) > 1 else 0.0),
        "foreground": [round(float(v), 4) for v in foreground(model, cells)],
    }


def decide(previous, linked, proposal, incumbent):
    """Keep the earlier hypothesis on conflicting structural evidence."""
    if not proposal["label"]:
        return "abstain"
    if linked["changed"]:
        if (
            previous["label"] != linked["label"]
            and incumbent
            and incumbent["label"] == previous["label"]
            and incumbent["margin"] > 0.015
            # Both crops can support their own class. Do not overrule
            # stronger evidence merely because the other crop was first.
            and (
                proposal["label"] != linked["label"]
                or incumbent["margin"] > proposal["margin"]
            )
        ):
            return "protect_object"
        if proposal["label"] != linked["label"] and proposal["margin"] > 0.02:
            return "contradiction"
    elif (
        linked["reason"] == "weak_agreement"
        and proposal["label"] == linked["label"]
        and linked["label"] != previous["label"]
        and linked["support"] >= 0.72
        and proposal["coherence"] >= 0.18
        and proposal["margin"] >= 0.025
        and proposal["score"] >= 0.10
        and len(proposal["nodes"]) >= 4
        and (not incumbent or incumbent["label"] != previous["label"])
    ):
        return "corroborated"
    return "abstain"


def review(im, records, extract, context, ranked, linked, regions, alternatives):
    """Compare at most two crops. Never promote an ineligible label or invent a box."""
    trace = {"version": POLICY, "changed": False}
    if not context or "neighbors" not in linked:
        return ranked, trace | {"reason": "no_candidate"}
    model = fit(records)
    if len(model[0]) < 2 or linked["label"] not in model[0]:
        return ranked, trace | {"reason": "need_examples"}
    old = context[0]
    boxes = [linked["box"]]
    if not old["scene"] and old["box"] != boxes[0] and old["label"] in model[0]:
        boxes.append(old["box"])
    maps = extract([im.crop((x, y, x + w, y + h)) for x, y, w, h in boxes], 224)
    info = [explain(model, g, b) for b, g in zip(boxes, maps)]
    incumbent = info[1] if len(info) > 1 else None
    if old["box"] == boxes[0] and not old["scene"]:
        incumbent = info[0]
    reason = decide(old, linked, info[0], incumbent)
    trace.update(reason=reason, proposal=info[0], incumbent=incumbent)
    if reason in ("protect_object", "contradiction"):
        return context, trace | {"changed": True}
    if reason == "corroborated":
        label = linked["label"]
        hit = alternatives[label][1][regions.index(boxes[0])]
        winner = hit | {
            "similarity": round(hit["similarity"], 4),
            "rank_score": round(hit["rank_score"], 4),
        }
        return [winner] + [
            h for h in context if h["scene"] or h["label"] != label
        ], trace | {"changed": True}
    return ranked, trace
