"""Local RAG invariants. Unit tests never fetch a model or access private data."""

import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_rag as r


def test_relative_frame():
    boxes = np.array([[4, 18, 14, 21], [58, 72, 24, 19]])
    vector = r.relational(boxes, [800, 1700])
    assert vector.shape == (r.REL_DIM,)
    moved = (boxes * 2.5 + [-48, 94, 0, 0])[::-1]
    np.testing.assert_allclose(vector, r.relational(moved, [3400, 1600]), atol=1e-6)
    reversed_z = r.relational(boxes, [1700, 800])
    assert r.layout_scores(np.array([reversed_z]), vector)[0] < 0.2
    np.testing.assert_allclose(
        r.layout_scores(np.array([vector, reversed_z]), r.relational(boxes)), 1.0
    )
    flipped = boxes.copy()
    flipped[:, 1] = -boxes[:, 1] - boxes[:, 3]
    assert not np.allclose(r.relational(flipped), r.relational(boxes))
    for bad in [[], [[0, 0, 0, 1]] * 2, [[0, 0, np.inf, 1]] * 2]:
        with pytest.raises(ValueError):
            r.relational(bad)


def test_overlap_and_contact():
    a = [0, 0, 10, 10]
    overlap = r.relational([a, [4, 4, 10, 10]])
    contact = r.relational([a, [10, 0, 5, 10]])
    separate = r.relational([a, [11, 0, 5, 10]])
    assert overlap[10] > 0 and contact[10] == 0
    assert contact[11] == 1 and separate[11] == 0


def test_visual_independent_of_hidden_data():
    im = Image.new("RGBA", (80, 50), "white")
    im.paste("red", (4, 7, 32, 36))
    v = r.visual(im)
    assert v.shape == (r.VIS_DIM,)
    assert v @ v == pytest.approx(1.0)
    im.putalpha(0)
    assert not r.visual(im).any()


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "corpus.sqlite"
    monkeypatch.setenv("FLOWSIGHT_RAG_DB", str(path))
    im = Image.new("RGBA", (64, 32), "white")
    im.paste("red", (8, 4, 21, 24))
    im.paste("blue", (39, 8, 55, 28))
    packet = r.space.pack(r.space.Scene(im))
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        CREATE TABLE meta(key TEXT,value TEXT);
        CREATE TABLE scenes(id INTEGER,pair_id INTEGER,split TEXT,doc TEXT,geometry TEXT,
        embedding BLOB,visual BLOB,relational BLOB,rgba_sha TEXT,fsd_sha TEXT,fsd BLOB);
        CREATE VIRTUAL TABLE words USING fts5(doc);""")
        db.executemany(
            "INSERT INTO meta VALUES (?,?)",
            [("ready", "yes"), ("schema", r.SCHEMA), ("encoder", r.SIGNATURE)],
        )
        for k in range(1, 7):
            panels = [
                {
                    "shape": "círculo",
                    "color": "rojo",
                    "box": [8, 4, 13, 20],
                    "wh_mm": [100, 130],
                },
                {
                    "shape": "rombo",
                    "color": "azul",
                    "box": [39, 8, 16, 20],
                    "wh_mm": [90, 120],
                },
            ]
            for i, p in enumerate(panels):
                p["xyz_mm"] = [0, 0, 1500 if (k + i) % 2 else 3000]
            geom = {
                "panels": panels,
                "layout": "separated",
                "relation": "alineados",
                "overlap_pixels": 0,
                "nearest": "rojo" if k % 2 else "azul",
            }
            split = "test" if k < 3 else "train"
            vector = np.ones(r.TEXT_DIM, dtype="<f4")
            doc = "círculo rojo a la izquierda y rombo azul a la derecha"
            db.execute(
                "INSERT INTO scenes VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    k,
                    (k - 1) // 2,
                    split,
                    doc,
                    json.dumps(geom),
                    vector.tobytes(),
                    r.visual(im).tobytes(),
                    r.geometry_vector(geom).tobytes(),
                    r.px.digest(im).hex(),
                    hashlib.sha256(packet).hexdigest(),
                    packet,
                ),
            )
            if split == "train":
                db.execute("INSERT INTO words(rowid,doc) VALUES (?,?)", (k, doc))
        db.commit()
    return path


def test_search_and_counterexamples(db_path, tmp_path):
    with closing(r.open_index(db_path)) as db:
        q = np.ones(r.TEXT_DIM) / np.sqrt(r.TEXT_DIM)
        hits = r.search(db, "un disco carmesí a la izquierda", query_vector=q)
        assert len(hits) == 2 and {h["id"] for h in hits} == {3, 5}
        assert r.search(db, "un disco carmesí a la derecha", query_vector=q) == []
        assert r.search(db, "un perro", query_vector=q) == []
        assert r.search(db, "círculo", mode="lexical")
        assert not r.search(db, "zzzzzz", mode="lexical")
        assert r.search(db, like_id=3, structure_only=True)[0]["id"] == 5
        assert r.search(db, like_id=2, structure_only=True)[0]["id"] == 4
        assert r.search(db, boxes=[[0, 0, 1, 1], [10000, 0, 1, 1]]) == []
        msg = r.context(hits, 512)
        assert len(msg) <= 512 and "[S3]" in msg and "[S4]" in msg
        assert r.context([]).startswith("NO_MATCH")
        target = tmp_path / "copy.fsd"
        r.extract(db, 3, target)
        assert r.space.read(target).image.size == (64, 32)
        with pytest.raises(FileExistsError):
            r.extract(db, 3, target)
        with pytest.raises(sqlite3.OperationalError):
            db.execute("UPDATE meta SET value='replaced'")


def test_mcp(db_path):
    from flowsight_mcp import flowsight_recall

    assert "[S5]" in flowsight_recall(like_id=3, structure_only=True)
    assert "colores sin cambios" in flowsight_recall(like_id=3, structure_only=True)
    compact = flowsight_recall(like_id=3, structure_only=True, max_chars=512)
    assert "[S5]" in compact and "[S6]" in compact and len(compact) <= 512
    assert flowsight_recall().startswith("DENY")
    assert flowsight_recall(boxes=[[0, 1]]).startswith("DENY")
    assert flowsight_recall(query="red", like_id=3, structure_only=True).startswith(
        "DENY"
    )
    assert flowsight_recall(like_id=3, limit=0).startswith("DENY")
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("UPDATE meta SET value='wrong' WHERE key='encoder'")
        db.commit()
    assert flowsight_recall(like_id=3).startswith("DENY")
