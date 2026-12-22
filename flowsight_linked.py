"""Bind multiple views to one confirmed object and learn a same-class metric."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

VERSION = "linked-1"  # storage format
POLICY = "linked-2"
WIDTH = 1280
VIEWS = {
    "scene": WIDTH,
    "surround": WIDTH,
    "small": WIDTH,
    "parts": 512,
    "outline": 256,
}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-7)


def _expand(size, box):
    x, y, w, h = box
    a, b = min(size[0], w * 2), min(size[1], h * 2)
    l, t = max(0, min(size[0] - a, x - w // 2)), max(0, min(size[1] - b, y - h // 2))
    return l, t, l + a, t + b


def _outline(patch):
    img = patch.resize((64, 64), Image.Resampling.BILINEAR)
    gray = np.asarray(
        Image.alpha_composite(Image.new("RGBA", img.size, "#808080"), img).convert("L")
    )
    grad = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    )
    return unit(cv2.resize(grad, (16, 16), interpolation=cv2.INTER_AREA).ravel())


def describe(im, boxes, extract):
    """One view of the full photo plus local context, degraded crop and internal layout."""
    scene = unit(extract([im], 224)[0].mean(axis=(1, 2)))
    out = []
    for start in range(0, len(boxes), 4):
        group = boxes[start : start + 4]
        crops = [im.crop((x, y, x + w, y + h)) for x, y, w, h in group]
        surrounds = [im.crop(_expand(im.size, b)) for b in group]
        tiny = [c.resize((32, 32), Image.Resampling.BOX) for c in crops]
        context = unit(extract(surrounds, 224).mean(axis=(2, 3)))
        small = unit(extract(tiny, 224).mean(axis=(2, 3)))
        maps = extract(crops, 224)
        # Pool four quadrants relative to the whole object. Fold 1280 channels
        # into 128 buckets with fixed alternating signs. No absolute coordinates.
        for i, grid in enumerate(maps):
            parts = np.stack(
                [
                    grid[:, y : y + 3, x : x + 3].mean(axis=(1, 2))
                    for y in (0, 4)
                    for x in (0, 4)
                ]
            )
            residual = (parts - grid.mean(axis=(1, 2))).reshape(4, 10, 128)
            layout = unit((residual[:, ::2] - residual[:, 1::2]).sum(axis=1).ravel())
            out.append(
                np.concatenate(
                    (scene, context[i], small[i], layout, _outline(crops[i]))
                )
            )
    values = np.asarray(out, dtype="<f4")
    if (
        values.shape != (len(boxes), sum(VIEWS.values()))
        or not np.isfinite(values).all()
    ):
        raise ValueError("invalid linked embeddings")
    return values


def init(db):
    db.execute("""CREATE TABLE IF NOT EXISTS linked_views(
        lesson INTEGER PRIMARY KEY, version TEXT NOT NULL, views BLOB NOT NULL)""")


def store(db, lesson, vector):
    init(db)
    db.execute(
        "INSERT OR REPLACE INTO linked_views VALUES(?,?,?)",
        (lesson, VERSION, vector.astype("<f4").tobytes()),
    )


def available(db):
    return (
        db is not None
        and db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='linked_views'"
        ).fetchone()
        is not None
    )


def withdraw(db, lesson):
    if available(db):
        db.execute("DELETE FROM linked_views WHERE lesson=?", (lesson,))


def read(db, rows):
    if not available(db):
        raise ValueError("linked requires confirmed multi-view lessons")
    indices = {
        r["id"]: i for i, r in enumerate(rows) if r["positive"] and not r["scene"]
    }
    ids, values = [], []
    for lesson, blob in db.execute(
        "SELECT lesson,views FROM linked_views WHERE version=? ORDER BY lesson",
        (VERSION,),
    ):
        if lesson not in indices:
            continue
        if not isinstance(blob, bytes) or len(blob) != sum(VIEWS.values()) * 4:
            raise ValueError("invalid linked embedding length")
        ids.append(indices[lesson])
        values.append(np.frombuffer(blob, "<f4"))
    if not ids:
        raise ValueError("linked requires confirmed multi-view lessons")
    matrix = np.stack(values)
    if not np.isfinite(matrix).all():
        raise ValueError("invalid linked embeddings")
    return np.asarray(ids), matrix


def split(objects, views):
    chunks = np.split(views, np.cumsum(list(VIEWS.values()))[:-1], axis=1)
    features = {"object": objects, **dict(zip(VIEWS, chunks))}
    # The change from the neighborhood to the object is itself a direction.
    features["contrast"] = unit(features["object"] - features["surround"])
    return features


def metric(bank, labels, photos):
    """Fit on within-class versus between-class pairs, never a photo against itself.

    Rebuild from the current transaction on each linked query. Cap training cost
    independently of retrieval size and retain no withdrawn vectors in a cache.
    """
    sample = np.linspace(0, len(labels) - 1, min(len(labels), 256), dtype=int)
    i, j = np.triu_indices(len(sample), 1)
    left, right = sample[i], sample[j]
    keep = photos[left] != photos[right]
    left, right = left[keep], right[keep]
    same = labels[left] == labels[right]
    if not same.any() or same.all():
        return None
    # Center each view separately. Raw outline cosines and raw CNN cosines
    # have different baselines, especially for very low resolution crops.
    means = {name: values[sample].mean(axis=0) for name, values in bank.items()}
    keys = list(bank)
    columns = []
    for key in keys:
        z = unit(bank[key][sample] - means[key])
        columns.append((z @ z.T)[i[keep], j[keep]])
    x = np.column_stack(columns).astype(np.float64)
    w = np.where(same, 0.5 / same.sum(), 0.5 / (~same).sum())
    center = w @ x
    x -= center
    gram = (x.T * w) @ x
    penalty = 0.15 * np.maximum(gram.diagonal(), 1e-5)
    weights = np.linalg.solve(
        gram + np.diag(penalty), (x.T * w) @ (same.astype(float) - 0.5)
    )
    if not np.isfinite(weights).all():
        raise ValueError("invalid cross-view metric")
    return means, center, weights


def rerank(
    im,
    regions,
    rows,
    memory,
    vectors,
    linked,
    alternatives,
    hits,
    extract,
    provided=False,
):
    """Only reconsider eligible crops. Keep the negative gate and original evidence."""
    indices, views = linked
    trace = {"version": POLICY, "examples": len(indices), "changed": False}

    def keep(reason):
        return hits, trace | {"reason": reason}

    candidates = [
        i
        for i, (_, _, w, h) in enumerate(regions)
        if provided or w * h <= 0.02 * im.width * im.height
    ]
    if not candidates or not alternatives or not hits:
        return keep("no_eligible_crop")
    labels = np.array([rows[j]["label"] for j in indices])
    photos = np.array([rows[j]["sha"] for j in indices])
    bank = split(memory[indices], views)
    fit = metric(bank, labels, photos)
    if fit is None:
        return keep("need_pairs")
    means, center, weights = fit
    trace["weights"] = {k: round(float(w), 5) for k, w in zip(bank, weights)}
    query = split(
        vectors[candidates], describe(im, [regions[i] for i in candidates], extract)
    )
    cos = np.stack(
        [unit(query[k] - means[k]) @ unit(bank[k] - means[k]).T for k in bank], axis=-1
    )
    strength = 0.5 + (cos - center) @ weights
    options = []
    for q, i in enumerate(candidates):
        for name, (_, eligible) in alternatives.items():
            if i not in eligible:
                continue
            group = np.flatnonzero(labels == name)
            order = group[np.argsort(-strength[q, group], kind="stable")]
            # Independent confirmations only. A single photograph cannot vote twice.
            voters = []
            sources = set()
            for j in order:
                if photos[j] not in sources:
                    voters.append(j)
                    sources.add(photos[j])
                if len(voters) == 3:
                    break
            if len(voters) < 2:
                continue
            support = float(np.mean(strength[q, voters]))
            options.append((support, q, name, voters, eligible[i]))
    if not options:
        return keep("need_support")
    options.sort(key=lambda option: -option[0])
    best, q, name, voters, hit = options[0]
    rival = max((s for s, _, other, _, _ in options if name != other), default=0.5)
    trace.update(
        label=name,
        box=hit["box"],
        support=round(best, 5),
        margin=round(best - rival, 5),
        previous={"label": hits[0]["label"], "box": hits[0]["box"]},
        neighbors=[
            {
                "id": rows[indices[j]]["id"],
                "score": round(float(strength[q, j]), 5),
                "similarity": {
                    k: round(float(value), 5) for k, value in zip(bank, cos[q, j])
                },
            }
            for j in voters
        ],
    )
    if best < 0.85 or best - rival < 0.12:
        return keep("weak_agreement")
    if name == hits[0]["label"] and hit["box"] == hits[0]["box"]:
        return keep("confirmed")
    # A close-up can identify a distinctive part without covering the object.
    # Keep an already named object if the new crop weakens its appearance match.
    if name == hits[0]["label"] and hit["similarity"] < hits[0]["similarity"] - 0.02:
        return keep("weaker_same_class_crop")
    # This is a separate reranking stage. Preserve first-stage rank and cosine
    # for audit rather than passing the pair fit off as a probability.
    winner = hit | {
        "similarity": round(hit["similarity"], 4),
        "rank_score": round(hit["rank_score"], 4),
    }
    return [winner] + [h for h in hits if h["scene"] or h["label"] != name], trace | {
        "changed": True,
        "reason": "agreement",
    }
