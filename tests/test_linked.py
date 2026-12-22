"""Semantic links live and disappear with the positive object lesson."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import flowsight_linked as links
import flowsight_mcp as mcp
import flowsight_memory as v

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from linked_eval import check


def maps(patches, size):
    a = np.zeros((len(patches), 1280, size // 32, size // 32), np.float32)
    for i, patch in enumerate(patches):
        rgb = np.array(patch.convert("RGB")).mean(axis=(0, 1))
        a[i, :3] = rgb[:, None, None]
    return a


@pytest.fixture
def photos(tmp_path, monkeypatch):
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(v, "features", maps)
    paths = []
    for i in range(5):
        photo = Image.new("RGB", (72, 64), ("red" if i % 2 == 0 else "blue"))
        photo.paste("gray", (16, 16, 40, 40))
        photo.putpixel((0, 0), (i, 0, 1))
        path = tmp_path / f"{i}.png"
        photo.save(path)
        paths.append(str(path))
    return paths


BOX = [16, 16, 24, 24]


def test_opt_in_and_withdrawal(photos):
    p = photos[0]
    assert mcp.visual_teach(p, "ave", BOX, link_scales=True).startswith("DENY")
    assert mcp.visual_teach(
        p, "cielo", confirmed=True, scene=True, link_scales=True
    ).startswith("DENY")
    with pytest.raises(ValueError, match="positive"):
        v.learn(p, "ave", BOX, confirmed=True, positive=False, link_scales=True)
    receipt = v.learn(p, "ave", BOX, confirmed=True)
    before = v.recall(p, BOX)
    assert mcp.visual_recall(p, BOX, selector="linked").startswith("DENY")
    assert (
        v.recall(p, locator="grid", selector="linked", propose_only=True)["hits"] == []
    )
    for _ in range(2):
        upgrade = json.loads(
            mcp.visual_teach(p, "ave", BOX, confirmed=True, link_scales=True)
        )
        assert upgrade["id"] == receipt["id"] and upgrade["status"] == "DUPLICATE"
        assert upgrade["linked"] == links.VERSION
    assert v.recall(p, BOX) == before
    assert v.recall(p, BOX, selector="linked")["linked"]["reason"] == "same_image"
    with v.database() as db:
        assert db.execute("SELECT count(*) FROM linked_views").fetchone()[0] == 1
    v.forget(receipt["id"], True)
    with v.database() as db:
        assert db.execute("SELECT count(*) FROM linked_views").fetchone()[0] == 0


def test_identical_object_distinct_surrounds(photos):
    for i, p in enumerate(photos[:4]):
        v.learn(
            p, ("ave" if i % 2 == 0 else "avión"), BOX, confirmed=True, link_scales=True
        )
    path = photos[4]
    # Equal gray crops. Only the associated views distinguish the two groups.
    result = json.loads(mcp.visual_recall(path, BOX, selector="linked"))
    info = result["linked"]
    assert info["label"] == "ave" and info["reason"] == "confirmed"
    assert {n["id"] for n in info["neighbors"]} == {1, 3}
    assert info["weights"]["scene"] > 0 and info["weights"]["object"] == 0
    assert mcp.visual_reject(path, "ave", BOX, True).startswith("{")
    blocked = v.recall(path, BOX, selector="linked")
    assert all(h["label"] != "ave" for h in blocked["hits"])
    assert blocked["linked"]["reason"] == "same_image"


def test_linked_promotes_lower_rank_without_lifting_veto(photos):
    for i in [1, 0, 3, 2]:
        v.learn(
            photos[i],
            ("ave" if i % 2 == 0 else "auto"),
            BOX,
            confirmed=True,
            link_scales=True,
        )
    old = v.recall(photos[4], BOX, limit=1)
    new = v.recall(photos[4], BOX, limit=1, selector="linked")
    assert old["hits"][0]["label"] == "auto" and new["hits"][0]["label"] == "ave"
    assert len(new["hits"]) == 1
    check(old, new)
    v.forget(2, True)
    after = v.recall(photos[4], BOX, selector="linked")
    assert after["hits"][0]["label"] == "auto"
    assert after["linked"]["examples"] == 3


def test_metric_requires_independent_positive_and_negative_pairs():
    x = {"scene": np.eye(4)}
    names = np.array(["cat", "cat", "bird", "bird"])
    assert links.metric(x, names, np.array(["a", "a", "b", "b"])) is None
    assert links.metric(x, np.array(["cat"] * 4), np.arange(4)) is None
    assert links.metric(x, names, np.arange(4)) is not None


def test_bad_blobs_are_rejected_and_do_not_break_default(photos):
    v.learn(photos[0], "ave", BOX, confirmed=True, link_scales=True)
    for raw in (
        b"bad",
        np.full(sum(links.VIEWS.values()), np.nan, dtype="<f4").tobytes(),
    ):
        with v.database(True) as db:
            db.execute("UPDATE linked_views SET views=?", (raw,))
        with pytest.raises(ValueError, match="invalid linked"):
            v.recall(photos[1], BOX, selector="linked")
        assert v.recall(photos[0], BOX)["hits"][0]["same_image"]


def test_preserve_stronger_box_of_same_class(photos):
    for i in range(4):
        v.learn(
            photos[i],
            ("ave" if i % 2 == 0 else "auto"),
            BOX,
            confirmed=True,
            link_scales=True,
        )
    with v.database() as db:
        rows = list(db.execute("SELECT * FROM lessons ORDER BY id"))
        views = links.read(db, rows)
    _, im = v.load(photos[4], None)
    memory = np.stack([np.frombuffer(r["vector"], "<f4") for r in rows])
    old = [{"label": "ave", "scene": False, "box": [2, 2, 50, 50], "similarity": 0.8}]
    hit = {"label": "ave", "box": BOX, "similarity": 0.7, "rank_score": 0.7}
    args = (
        im,
        [BOX],
        rows,
        memory,
        v.encode(im, [BOX]),
        views,
        {"ave": ([0, 2], {0: hit})},
        old,
        maps,
    )
    kept, trace = links.rerank(*args, provided=True)
    assert kept == old and trace["reason"] == "weaker_same_class_crop"
    hit["similarity"] = 0.79
    changed, trace = links.rerank(*args, provided=True)
    assert trace["changed"] and changed[0]["box"] == BOX


def test_unseen_query_cannot_restore_a_rejected_label(photos, tmp_path):
    for i in range(4):
        v.learn(
            photos[i],
            ("ave" if i % 2 == 0 else "auto"),
            BOX,
            confirmed=True,
            link_scales=True,
        )
    other = tmp_path / "negative.png"
    with Image.open(photos[4]) as im:
        im.putpixel((0, 0), (31, 12, 14))
        im.save(other)
    v.learn(str(other), "ave", BOX, confirmed=True, positive=False)
    result = v.recall(photos[4], BOX, selector="linked")
    assert result["linked"]["reason"] != "same_image"
    assert all(hit["label"] != "ave" for hit in result["hits"])


def test_folds_keep_sources_disjoint():
    from linked_folds import folds

    labels = np.array(["a", "b"] * 10)
    photos = np.arange(20)
    groups = folds(labels, photos)
    for fold in range(5):
        assert list(labels[groups == fold]) == ["a", "b", "a", "b"]
    photos[1] = photos[0]
    with pytest.raises(ValueError, match="distinct photos"):
        folds(labels, photos)
