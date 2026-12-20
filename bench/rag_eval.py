"""Evaluate retrieval on grouped test data and compare representations."""

import argparse
import hashlib
import io
import json
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_rag as rag

COLOR = {
    "rojo": "red",
    "amarillo": "yellow",
    "verde": "green",
    "naranja": "orange",
    "morado": "purple",
    "azul": "blue",
}
FORM = {
    "círculo": "circle",
    "rombo": "diamond",
    "triángulo": "triangle",
    "rectángulo": "rectangle",
}


def by_color(g):
    return tuple(p["color"] for p in g["panels"])


def structure(g):
    return (g["layout"], g["relation"], g["nearest"] == g["panels"][0]["color"])


def evaluate(db):
    # Verify every held-out packet is separate from the training index.
    if db.execute(
        "SELECT 1 FROM scenes GROUP BY rgba_sha HAVING count(DISTINCT split)>1"
    ).fetchone():
        raise ValueError("RGB leakage")
    test = db.execute(
        "SELECT id,geometry,fsd FROM scenes WHERE split='test' AND id%2=1 ORDER BY id"
    ).fetchall()
    if not test:
        raise ValueError("no test cases")
    summary = Counter()
    records = []
    public = {key for (key,) in db.execute("SELECT id FROM scenes WHERE split='train'")}

    def check(name, hits, criterion, k=5):
        ids = [h["id"] for h in hits]
        if not set(ids) <= public:
            raise ValueError("test IDs returned by index")
        flags = [criterion(h["geometry"]) for h in hits]
        summary[name + "_n"] += 1
        summary[name + "_top1"] += int(any(flags[:1]))
        summary[name + "_top5"] += int(any(flags[:k]))
        row[name] = {"ids": ids, "matches": flags}

    for j, (key, raw, packet) in enumerate(test):
        g = json.loads(raw)
        row = {"test_id": key}
        records.append(row)
        a, b = g["panels"]
        boxes = np.array([a["box"], b["box"]], np.float64)
        transformed = boxes * 3.5 + [71, -13, 0, 0]
        if not np.allclose(
            rag.relational(boxes), rag.relational(transformed[::-1]), atol=1e-6
        ):
            raise ValueError("relational transform failed")
        summary["invariant"] += 1
        hits = rag.search(db, like_id=key, structure_only=True, limit=5)
        check(
            "structure", hits, lambda found, ref=g: structure(found) == structure(ref)
        )
        if hits:
            changed = all(
                p["shape"] != q["shape"] and p["color"] != q["color"]
                for p, q in zip(g["panels"], hits[0]["geometry"]["panels"])
            )
            summary["different_shapes_and_colors"] += int(changed)
            summary["different_and_matched"] += int(
                changed and row["structure"]["matches"][0]
            )
        if j % 4:
            continue
        # Unknown RGBA after a lossy round trip, no camera metadata or labels.
        buf = io.BytesIO()
        rag.space.unpack(packet).image.convert("RGB").save(buf, "JPEG", quality=75)
        buf.seek(0)
        with Image.open(buf) as im:
            query_image = im.convert("RGBA")
        images = rag.search(db, image=query_image, limit=5)
        check("image", images, lambda found, ref=g: by_color(found) == by_color(ref))
        detected = rag.search(db, image=query_image, structure_only=True, limit=5)
        check(
            "estimated_layout",
            detected,
            lambda found, ref=g: structure(found)[:2] == structure(ref)[:2],
        )
        # Same object at the same side, asked in Spanish or English. Captions are Spanish.
        for lang, prompt in (
            ("es", f"{a['shape']} {a['color']} a la izquierda"),
            ("en", f"a {COLOR[a['color']]} {FORM[a['shape']]} on the left"),
        ):
            row[lang] = prompt
            qv = rag.encoder(rag.model_dir()).encode([prompt], query=True)[0]
            for mode in ("lexical", "dense", "hybrid"):
                hits = rag.search(db, prompt, mode=mode, limit=5, query_vector=qv)
                check(
                    lang + "_" + mode,
                    hits,
                    lambda found, ref=a: all(
                        found["panels"][0][attr] == ref[attr]
                        for attr in ("shape", "color")
                    ),
                )
        if j % 40 == 0:
            print("evaluated", j + 1, flush=True)
    return {"summary": dict(summary), "cases": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with closing(rag.open_index(rag.database())) as db:
        report = evaluate(db)
    with rag.database().open("rb") as f:
        checksum = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(block)
        report["db_sha256"] = checksum.hexdigest()
    rag.px._write(args.out, (json.dumps(report, ensure_ascii=False) + "\n").encode())
    print(json.dumps(report["summary"], sort_keys=True))
