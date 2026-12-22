"""Private example-based learning. Frozen MobileNet features, no class predictions."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import unicodedata
import urllib.request
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import flowsight_adaptive as adaptive
import flowsight_attention as attention
import flowsight_box_encoder as encoder
import flowsight_coverage as coverage
import flowsight_decision as decision
import flowsight_edges as edges
import flowsight_verify as whole
import flowsight_guided as guided
import flowsight_linked as linked
import flowsight_multiscale as multiscale
import flowsight_pairwise as pairwise
import flowsight_parts as parts
import flowsight_pixels as px
import flowsight_recurrent as recurrent
import flowsight_relations as rel
import flowsight_selection as selection
import flowsight_space as space

REVISION = "b055c14ebe95ca2df473547484e4d447867951ed"
SHA = "c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f"
MODEL = (
    Path(__file__).resolve().parent / "reports/pixels-local/visual/mobilenetv2-7.onnx"
)
VERSION = "mobilenetv2-pool-rgb-v1"
LOCK = threading.Lock()
ERRORS = px.ERRORS + (cv2.error, sqlite3.Error, OverflowError, RuntimeError)
LIMIT = 4096


def fetch():
    if not MODEL.exists():
        url = f"https://huggingface.co/onnxmodelzoo/mobilenetv2-7/resolve/{REVISION}/{MODEL.name}"
        with urllib.request.urlopen(url, timeout=90) as src:
            data = src.read(15_000_000)
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("invalid MobileNet model")
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        px._write(MODEL, data)
    model()
    print("verified", SHA, MODEL.name)


@lru_cache(maxsize=1)
def model():
    if not MODEL.exists():
        raise ValueError("install first with python3 flowsight_memory.py fetch")
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("MobileNet checksum mismatch")
    # In OpenCV 5 the default engine can silently return the final classifier
    # when requesting an intermediate feature map. Pin classic where available.
    args = (cv2.dnn.ENGINE_CLASSIC,) if hasattr(cv2.dnn, "ENGINE_CLASSIC") else ()
    net = cv2.dnn.readNetFromONNX(str(MODEL), *args)
    name = next(
        (
            n
            for n in net.getLayerNames()
            if n.endswith("mobilenetv20_features_relu1_fwd")
        ),
        None,
    )
    if not name:
        raise ValueError("missing MobileNet feature layer")
    return net, name


def features(patches, size):
    images = []
    for patch in patches:
        rgba = patch.resize((size, size), Image.Resampling.BILINEAR)
        images.append(
            np.asarray(
                Image.alpha_composite(
                    Image.new("RGBA", rgba.size, "#808080"), rgba
                ).convert("RGB")
            )
        )
    batch = np.asarray(images, np.float32) / 255
    batch = (batch - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32
    )
    with LOCK:
        net, layer = model()
        net.setInput(np.ascontiguousarray(batch.transpose(0, 3, 1, 2)))
        out = net.forward(layer).copy()
    if (
        out.shape != (len(images), 1280, size // 32, size // 32)
        or not np.isfinite(out).all()
    ):
        raise ValueError("invalid feature map")
    return out


def proposals(im):
    """Class-agnostic proposals. Deliberately accepts no label or memory."""
    w, h = im.size
    energy = np.linalg.norm(features([im], 448)[0], axis=0)
    heat = cv2.resize(energy, (w, h), interpolation=cv2.INTER_LINEAR)
    boxes = []
    for q in (75, 88, 60, 94):
        mask = (heat > np.percentile(energy, q)).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, bw, bh, area in sorted(stats[1:].tolist(), key=lambda s: -s[4])[:3]:
            if area < w * h * 0.008:
                continue
            pad = int(min(bw, bh) * 0.08)
            a, b = max(0, x - pad), max(0, y - pad)
            boxes.append([a, b, min(w, x + bw + pad) - a, min(h, y + bh + pad) - b])
    edges = [
        list(r.box) for r in rel.regions(im, 6) if r.box[2] * r.box[3] >= w * h * 0.005
    ]
    ordered = []
    for i in range(max(len(boxes), len(edges))):
        for group in (boxes, edges):
            if i >= len(group):
                continue
            box = group[i]
            if (
                min(box[2:]) >= 8
                and box[2] * box[3] < 0.93 * w * h
                and all(rel.iou(box, b) < 0.75 for b in ordered)
            ):
                ordered.append(box)
    return ordered[:10]


def attention_input(im):
    energy = np.linalg.norm(features([im], 448)[0], axis=0)
    return attention.describe(im, energy)


def _fit(db, locator):
    if locator not in ("auto", "learned", "coverage", "multiscale", "adaptive"):
        return None
    fit = attention.fitted(db)
    if locator in ("coverage", "multiscale", "adaptive") and fit is not None:
        return (*fit, coverage.fitted(db))
    return fit


def _invalidate(db):
    selection.invalidate(db)
    coverage.invalidate(db)
    decision.invalidate(db)


def _locate(im, locator, fit):
    if locator == "grid":
        # Fixed ten-window retrieval control, independent of learned attention
        # and saliency. The full frame is appended by recall as usual.
        w, h = im.size
        windows = []
        for fraction, offsets in ((0.5, (0, 0.5, 1)), (0.75, (0.5,))):
            a, b = round(w * fraction), round(h * fraction)
            if min(a, b) >= 8:
                windows.extend(
                    [round((w - a) * x), round((h - b) * y), a, b]
                    for y in offsets
                    for x in offsets
                )
        return windows, {"locator": "grid"}, None
    if locator not in (
        "auto",
        "baseline",
        "learned",
        "coverage",
        "multiscale",
        "adaptive",
    ):
        raise ValueError(
            "locator must be auto, baseline, grid, learned, coverage, multiscale or adaptive"
        )
    if locator != "baseline":
        # Only use the aggregate fit here, never saved labels or coordinates.
        if fit is not None:
            count, weights = fit[:2]
            spatial = features([im], 448)[0]
            matrix = attention.describe(im, np.linalg.norm(spatial, axis=0))
            regions = attention.rank(im.size, matrix, weights)
            used = {"locator": attention.VERSION, "training_images": count}
            if locator in ("coverage", "multiscale", "adaptive"):
                refined = coverage.refine(regions, im.size, spatial, fit[2])
                used["coverage"] = {
                    "version": coverage.VERSION,
                    "changed": refined != regions,
                }
                regions = refined
                if locator in ("multiscale", "adaptive"):
                    search = adaptive if locator == "adaptive" else multiscale
                    regions, used[locator] = search.refine(
                        im, regions, spatial, fit[2][0], features
                    )
            return regions, used, spatial
        if locator in ("learned", "coverage", "multiscale", "adaptive"):
            raise ValueError(
                f"need {attention.MIN_IMAGES} distinct confirmed object photos"
            )
    return proposals(im), {"locator": "baseline"}, None


def locate(im, locator):
    with database() as db:
        if db is not None and locator in ("coverage", "multiscale", "adaptive"):
            db.execute("BEGIN")
        fit = _fit(db, locator)
    return _locate(im, locator, fit)[:2]


def encode(im, boxes, *, grids=None):
    vectors = []
    for i in range(0, len(boxes), 5):
        crops = [px._crop(im, b)[1] for b in boxes[i : i + 5]]
        maps = features(crops, 224)
        if grids is not None:
            grids.extend(maps)
        block = maps.mean(axis=(2, 3))
        vectors.extend(
            block / np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-8)
        )
    return np.array(vectors, dtype="<f4")


def load(path, box):
    im = space.read(path).image
    if box is not None:
        if len(box) != 4 or not all(type(n) is int for n in box) or min(box[2:]) < 8:
            raise ValueError("box must be [x,y,width,height], minimum 8x8")
        px._crop(im, box)
    return px.digest(im).hex(), im.preview() if isinstance(im, px.Raster16) else im


def folder():
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return Path(
        os.environ.get("FLOWSIGHT_VISUAL_DIR") or base / "flowsight" / "visual"
    ).expanduser()


def check_private_location(root):
    if (
        root.is_symlink()
        or (root / "memory.sqlite").is_symlink()
        or any(
            (p / ".git").is_file() or (p / ".git" / "HEAD").is_file()
            for p in [root.resolve(), *root.resolve().parents]
        )
    ):
        raise ValueError("use a private directory outside git")


@contextmanager
def database(write=False):
    root = folder()
    file = root / "memory.sqlite"
    if not write and not file.exists():
        yield None
        return
    check_private_location(root)
    if write:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == "posix" and root.stat().st_mode & 0o077:
            raise ValueError("visual directory must be private (0700)")
        if not file.exists():
            try:
                os.close(os.open(file, os.O_EXCL | os.O_CREAT | os.O_WRONLY, 0o600))
            except FileExistsError:
                pass
    if os.name == "posix" and file.stat().st_mode & 0o077:
        raise ValueError("memory must be private (0600)")
    with (
        closing(
            sqlite3.connect(
                file.resolve().as_uri() + ("?mode=rw" if write else "?mode=ro"),
                uri=True,
            )
        ) as db,
        db,
    ):
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        if write:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS lessons(
              id INTEGER PRIMARY KEY, label TEXT, positive INTEGER, source TEXT,
              sha TEXT, box TEXT, scene INTEGER, encoder TEXT, created TEXT,
              vector BLOB, withdrawn TEXT)""")
            attention.init(db)
        yield db


def clean(name):
    name = " ".join(unicodedata.normalize("NFC", name).casefold().split())
    if (
        not 1 <= len(name) <= 64
        or not any(c.isalpha() for c in name)
        or not all(c.isalnum() or c in " -_." for c in name)
    ):
        raise ValueError("expected a short noun label")
    return name


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def learn(
    image_path,
    label,
    box=None,
    *,
    confirmed=False,
    scene=False,
    positive=True,
    source="human",
    link_scales=False,
    part_mask=None,
):
    if confirmed is not True:
        raise ValueError("requires an explicit correction or verified annotation")
    if scene != (box is None):
        raise ValueError(
            "objects need a confirmed box; scene=true only for whole scenes"
        )
    if part_mask is not None:
        mask = parts.mask_cells(part_mask)
        link_scales = True
    if link_scales and (scene or not positive):
        raise ValueError("scale links require a confirmed positive object")
    label = clean(label)
    source = clean(source)
    sha, im = load(image_path, box)
    box = box if box is not None else [0, 0, *im.size]
    vec = encode(im, [box])[0].tobytes()
    # A wrong name does not imply an empty patch. Only learn locations
    # from a confirmed positive object, never a rejected class or landscape.
    system = None
    if positive and not scene:
        system = attention.contribution(
            attention_input(im), attention.targets(im.size, box)
        )
    views = linked.describe(im, [box], features)[0] if link_scales else None
    if part_mask is not None:
        packed = parts.encode(features([px._crop(im, box)[1]], 224)[0])
    key = (label, sha, json.dumps(box), scene, VERSION)
    with database(True) as db:
        old = db.execute(
            "SELECT id,positive FROM lessons WHERE label=? AND sha=? AND box=? AND scene=? AND encoder=? AND withdrawn IS NULL",
            key,
        ).fetchone()
        if old:
            if bool(old["positive"]) != positive:
                raise ValueError(f"conflict with V{old['id']}; withdraw it first")
            upgraded = False
            if (
                system is not None
                and not db.execute(
                    "SELECT 1 FROM attention_examples WHERE lesson=? AND version=?",
                    (old["id"], attention.VERSION),
                ).fetchone()
            ):
                _invalidate(db)
                attention.store(db, old["id"], system)
                upgraded = True
            if views is not None:
                linked.store(db, old["id"], views)
            if part_mask is not None:
                parts.store(db, old["id"], packed, mask)
            return {
                "status": "DUPLICATE",
                "id": old["id"],
                "attention_added": upgraded,
                **({"linked": linked.VERSION} if link_scales else {}),
                **({"parts": parts.VERSION} if part_mask is not None else {}),
            }
        if (
            db.execute(
                "SELECT count(*) FROM lessons WHERE withdrawn IS NULL"
            ).fetchone()[0]
            >= LIMIT
        ):
            raise ValueError("visual memory full")
        _invalidate(db)
        cur = db.execute(
            "INSERT INTO lessons(label,sha,box,scene,encoder,positive,source,created,vector) VALUES(?,?,?,?,?,?,?,?,?)",
            (*key, positive, source, now(), vec),
        )
        if system is not None:
            attention.store(db, cur.lastrowid, system)
        if views is not None:
            linked.store(db, cur.lastrowid, views)
        if part_mask is not None:
            parts.store(db, cur.lastrowid, packed, mask)
        return {
            "status": "TAUGHT" if positive else "REJECTED",
            "id": cur.lastrowid,
            "label": label,
            "box": box,
            "source": source,
            "attention_added": system is not None,
            **({"linked": linked.VERSION} if link_scales else {}),
            **({"parts": parts.VERSION} if part_mask is not None else {}),
        }


def forget(memory_id, confirmed=False):
    if not confirmed or memory_id < 1:
        raise ValueError("confirm an explicit lesson ID")
    if not (folder() / "memory.sqlite").exists():
        return {"status": "NOT_FOUND"}
    with database(True) as db:
        updated = db.execute(
            "UPDATE lessons SET withdrawn=?,vector=NULL WHERE id=? AND withdrawn IS NULL",
            (now(), memory_id),
        )
        if updated.rowcount:
            _invalidate(db)
            attention.withdraw(db, memory_id)
            linked.withdraw(db, memory_id)
            parts.withdraw(db, memory_id)
        return {
            "status": "WITHDRAWN" if updated.rowcount else "NOT_FOUND",
            "id": memory_id,
        }


def history(memory_id=None, label="", limit=10):
    if not 1 <= limit <= 30:
        raise ValueError("limit 1..30")
    if label:
        label = clean(label)
    with database() as db:
        if db is None:
            return []
        entries = db.execute(
            """SELECT id,label,positive,source,sha,box,scene,encoder,created,withdrawn
            FROM lessons WHERE (? IS NULL OR id=?) AND (?='' OR label=?) ORDER BY id DESC LIMIT ?""",
            (memory_id, memory_id, label, label, limit),
        )
        return [dict(row) | {"box": json.loads(row["box"])} for row in entries]


def _candidates(rows, sha, boxes, full, scores, label, used):
    """Use identical positive and counterexample gates for training and inference."""
    hits = []
    blocked = []
    alternatives = {}
    for name, scene in sorted({(r["label"], r["scene"]) for r in rows}):
        pos, neg = [], []
        for j, r in enumerate(rows):
            if (name, scene) == (r["label"], r["scene"]):
                (pos if r["positive"] else neg).append(j)
        candidates = {}
        for i, b in enumerate(boxes):
            if scene and b != full:
                continue
            j = max(pos, key=lambda k: scores[i, k]) if pos else None
            n = max(neg, key=lambda k: scores[i, k]) if neg else None
            score = float(scores[i, j]) if j is not None else 0
            negative = float(scores[i, n]) if neg else 0
            if (
                label
                and n is not None
                and negative >= 0.48
                and score < negative + 0.035
            ):
                blocked.append(
                    {"id": rows[n]["id"], "box": b, "similarity": round(negative, 4)}
                )
            if score < 0.48 or (negative and score < negative + 0.035):
                continue
            # Preserve raw cosine for audit. Discount later proposals and
            # full-image object guesses, never a repeated exact correction.
            priority = score
            if (
                used["locator"] == attention.VERSION
                and not scene
                and rows[j]["sha"] != sha
            ):
                priority -= 0.03 * float(np.log1p(i))
            candidates[i] = {
                "id": rows[j]["id"],
                "label": name,
                "box": b,
                "scene": bool(scene),
                "similarity": score,
                "rank_score": priority,
                "same_image": rows[j]["sha"] == sha,
                "against_id": None if n is None else rows[n]["id"],
                "against": round(negative, 4),
            }
        if candidates:
            best = max(candidates.values(), key=lambda hit: hit["rank_score"])
            hits.append(
                best
                | {
                    "rank_score": round(best["rank_score"], 4),
                    "similarity": round(best["similarity"], 4),
                }
            )
            if not scene:
                alternatives[name] = (pos, candidates)
    return hits, blocked, alternatives


def verify_ready():
    """True when the memory has everything verify needs.

    That is a fitted attention and coverage for multiscale, plus the confirmed
    multi-view lessons and object masks that linked and parts read.
    """
    try:
        with database() as db:
            return bool(
                db is not None
                and attention.fitted(db) is not None
                and coverage.fitted(db) is not None
                and linked.available(db)
                and parts.available(db)
            )
    except ValueError:
        # coverage.fitted raises on an untrained snapshot: keep the old path.
        return False


def selector_modes(selector):
    """Stages behind each arbitrated selector.

    Returns (arbitrate, check_whole, refine_edges, list_objects). edges, verify
    and instances all start from ranked; verify and instances add the
    whole-object switch, and instances also lists other objects.
    """
    staged = selector in ("edges", "verify", "instances")
    arbitrate = (
        "ranked" if staged else selector if selector in ("hypotheses", "ranked") else None
    )
    return (
        arbitrate,
        selector in ("verify", "instances"),
        staged,
        selector == "instances",
    )


def recall(
    image_path,
    box=None,
    limit=3,
    *,
    label="",
    propose_only=False,
    locator="auto",
    selector="auto",
    guided_details=False,
):
    if not 1 <= limit <= 10:
        raise ValueError("limit 1..10")
    if label:
        label = clean(label)
    if propose_only and (box is not None or label):
        raise ValueError("blind proposals take only an image")
    sha, im = load(image_path, box)
    defaulted = (
        selector == "auto"
        and locator == "auto"
        and box is None
        and not label
        and not propose_only
        and verify_ready()
    )
    if defaulted:
        # verify-1 replaced the auto choice on unlabeled full photos (22 Dec 2026).
        selector, locator = "verify", "multiscale"
    requested = selector
    arbitrate, check_whole, refine_edges, list_objects = selector_modes(selector)
    if arbitrate:
        selector = "recurrent"
    if selector not in (
        "auto",
        "legacy",
        "context",
        "decision",
        "linked",
        "parts",
        "guided",
        "recurrent",
    ):
        raise ValueError(
            "selector must be auto, legacy, context, decision, linked, parts, guided, recurrent, hypotheses, ranked, edges, verify or instances"
        )
    if selector in ("guided", "recurrent") and (
        locator not in ("multiscale", "adaptive") or label or box is not None
    ):
        raise ValueError(
            f"{requested if arbitrate else selector} requires multiscale or adaptive on an unlabeled full photo"
        )
    if selector == "decision" and (locator != "coverage" or label or box is not None):
        raise ValueError("decision requires coverage on an unlabeled full photo")
    if propose_only:
        regions, used = locate(im, locator)
        return {"regions": regions, "hits": [], "status": "PROPOSALS", **used}
    with database() as db:
        # Fit, policy and lessons must refer to the same revision, even during a write.
        if db is not None:
            db.execute("BEGIN")
        fit = _fit(db, locator) if box is None else None
        rows = (
            []
            if db is None
            else db.execute(
                """SELECT * FROM lessons WHERE withdrawn IS NULL AND encoder=?
            AND (?='' OR label=?) AND (?=0 OR scene=0) ORDER BY id LIMIT ?""",
                (VERSION, label, label, box is not None, LIMIT),
            ).fetchall()
        )
        if selector in ("linked", "parts", "guided", "recurrent"):
            if label:
                raise ValueError("linked recall takes no label hint")
            links = linked.read(db, rows)
            if selector in ("parts", "guided", "recurrent"):
                records = parts.read(db, rows)
        if selector == "decision":
            weights = decision.fitted(db)
        if selector == "auto":
            selector = selection.policy(db)
    regions, used, spatial = (
        _locate(im, locator, fit)
        if box is None
        else ([box], {"locator": "provided"}, None)
    )
    result = {"regions": regions, "hits": [], "status": "PROPOSALS", **used}
    if not rows:
        return result | {"status": "UNKNOWN"}
    full = [0, 0, *im.size]
    boxes = regions + [full] if box is None else regions
    # Previously corrected locations are useful on the original image, but
    # never enter class-agnostic proposals, even for repeat queries.
    if box is None:
        for row in rows:
            b = json.loads(row["box"])
            if row["sha"] == sha and b not in boxes and len(boxes) < 20:
                boxes.append(b)
    # Reuse the ten original maps without an extra MobileNet pass.
    grids = [] if selector in ("guided", "recurrent") else None
    vectors = encode(im, boxes, grids=grids) if grids is not None else encode(im, boxes)
    memory = np.frombuffer(b"".join(row["vector"] for row in rows), "<f4").reshape(
        len(rows), 1280
    )
    scores = np.clip(vectors @ memory.T, -1, 1)
    hits, blocked, alternatives = _candidates(
        rows, sha, boxes, full, scores, label, used
    )
    result["hits"] = sorted(hits, key=lambda h: -h["rank_score"])[:limit]
    # Keep the class ordering and its first-stage scores intact. The second
    # stage refines only the top object, never a scene or an explicit correction.
    if (
        selector in ("context", "decision", "linked", "parts", "guided", "recurrent")
        and spatial is not None
        and not label
        and hits
        and not result["hits"][0]["scene"]
        and not any(r["sha"] == sha for r in rows)
    ):
        top = result["hits"][0]
        pos, candidates = alternatives[top["label"]]
        choice, trace = selection.choose(
            candidates, im.size, spatial, rows, memory, scores, pos
        )
        if selector == "decision":
            measurements = decision.measure(
                candidates, im.size, spatial, rows, memory, scores, pos, fit[2][0]
            )
            choice, result["decision"] = decision.choose(
                candidates, choice, im.size, measurements, weights
            )
        winner = candidates[choice]
        result["selection"] = trace
        result["hits"][0] = winner | {
            "similarity": round(winner["similarity"], 4),
            "rank_score": top["rank_score"],
        }
    if selector in ("linked", "parts", "guided", "recurrent"):
        if any(r["sha"] == sha for r in rows):
            result["linked"] = {
                "version": linked.POLICY,
                "changed": False,
                "reason": "same_image",
            }
        else:
            ranked, result["linked"] = linked.rerank(
                im,
                regions,
                rows,
                memory,
                vectors,
                links,
                alternatives,
                result["hits"],
                features,
                provided=box is not None,
            )
            if selector in ("parts", "guided", "recurrent"):
                ranked, result["parts"] = parts.review(
                    im,
                    records,
                    features,
                    result["hits"],
                    ranked,
                    result["linked"],
                    regions,
                    alternatives,
                )
            result["hits"] = ranked[:limit]
        if selector in ("parts", "guided", "recurrent") and "parts" not in result:
            result["parts"] = {
                "version": parts.POLICY,
                "reason": "same_image",
                "changed": False,
            }
    if selector in ("guided", "recurrent"):
        result["hits"], result["guided"] = guided.review(
            result["hits"],
            records,
            im.size,
            spatial,
            grids,
            regions,
            alternatives,
            result["parts"]["reason"] == "same_image",
            guided_details,
        )
    if selector == "recurrent":
        extras = {}

        def evaluate(extra, name):
            maps = []
            extra_scores = np.clip(encode(im, extra, grids=maps) @ memory.T, -1, 1)
            _, _, accepted = _candidates(
                rows, sha, extra, full, extra_scores, name, used
            )
            extras.update(accepted.get(name, ([], {}))[1])
            return extras, maps

        result["recurrent"] = recurrent.review(
            im, result, records, spatial, fit[2][0], features, evaluate, guided_details
        )
        if arbitrate:
            result[arbitrate] = encoder.review(
                result,
                im.size,
                alternatives,
                extras,
                ranker=pairwise if arbitrate == "ranked" else None,
            )
        if check_whole:
            top = result["hits"][0] if result["hits"] else None
            rows_v = encoder.candidates(result)
            if top is None or top["scene"] or top["same_image"] or not rows_v:
                result["verify"] = {
                    "version": whole.VERSION,
                    "changed": False,
                    "reason": "no_object",
                    "verification": "PENDING",
                }
            else:
                labels_v, params_v = pairwise.model()
                xv = encoder.features(rows_v, im.size)
                sv = (
                    pairwise.score(xv, top["label"], labels_v, params_v)
                    if top["label"] in labels_v
                    else xv[:, 0] * 10
                )
                new, result["verify"] = whole.choose(
                    im, top["label"], top["box"], [r[2] for r in rows_v], sv, encode
                )
                if result["verify"]["changed"]:
                    result["hits"][0] = top | {"box": new}
        if refine_edges:
            top = result["hits"][0] if result["hits"] else None
            if (
                check_whole
                and top is not None
                and not top["scene"]
                and top["label"] not in whole.model()
            ):
                # edges-1 was fitted on the verifier's classes only.
                result["edges"] = {
                    "version": edges.VERSION,
                    "changed": False,
                    "reason": "unsupported_label",
                    "verification": "PENDING",
                }
            elif top is None or top["scene"] or top["same_image"]:
                result["edges"] = {
                    "version": edges.VERSION,
                    "changed": False,
                    "reason": "no_object",
                    "verification": "PENDING",
                }
            else:
                new, result["edges"] = edges.refine(
                    im, top["box"], top["label"], rows, memory, encode, features
                )
                if result["edges"]["changed"]:
                    result["hits"][0] = top | {"box": new}
        if list_objects:
            top = result["hits"][0] if result["hits"] else None
            pool_v = encoder.candidates(result) if top is not None else []
            if top is None or top["scene"] or top["same_image"]:
                result["instances"] = {
                    "version": whole.VERSION,
                    "reason": "no_object",
                    "boxes": [],
                    "verification": "PENDING",
                }
            else:
                found, info = whole.instances(
                    im,
                    top["label"],
                    top["box"],
                    [r[2] for r in pool_v],
                    encode,
                    lambda b: edges.refine(
                        im, b, top["label"], rows, memory, encode, features
                    )[0],
                )
                result["instances"] = info | {"boxes": found}
    if defaulted:
        result["auto"] = {"selector": "verify", "locator": "multiscale"}
    result["status"] = "HYPOTHESIS" if hits else "UNKNOWN"
    if blocked:
        result["counterexample"] = max(blocked, key=lambda x: x["similarity"])
        if not hits:
            result["status"] = "COUNTEREXAMPLE"
    return result


def verify(image_path, label, box=None):
    return recall(image_path, box, 1, label=clean(label))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch"])
    parser.parse_args()
    fetch()
