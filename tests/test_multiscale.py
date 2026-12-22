"""Invariants for bounded, class-independent attention at two resolutions."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

import flowsight_attention as attention
import flowsight_memory as visual
import flowsight_multiscale as zoom
from flowsight_relations import iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from multiscale_eval import check, panels

BOXES = [[i * 36, 0, 96, 88] for i in range(10)]


def field():
    spatial = np.zeros((1280, 14, 14), np.float32)
    spatial[0, 8, 10] = 1
    direction = np.zeros(1281)
    direction[0] = 1
    return spatial, direction


def test_geometry_at_borders():
    for size in [(423, 280), (250, 577), (391, 391)]:
        w, h = size
        for x, y in [(0, 0), (w - 21, h - 26), (w // 2, h // 2)]:
            crop = zoom._crop(size, [x, y, 21, 26])
            a, b, c, d = crop
            assert 0 <= a <= x < x + 21 <= a + c <= w
            assert 0 <= b <= y < y + 26 <= b + d <= h
            assert zoom._map([0, 0, 224, 224], (224, 224), crop) == crop
            assert zoom._map([112, 112, 112, 112], (224, 224), crop) == [
                a + 52,
                b + 52,
                52,
                52,
            ]


def test_find_small_square_without_a_label():
    photo = Image.new("RGBA", (448, 336), "#222")
    ImageDraw.Draw(photo).rectangle((320, 190, 351, 217), fill="#eee")
    calls = []

    def extract(patches, side):
        calls.append((len(patches), side))
        return np.ones((len(patches), 1280, 7, 7), np.float32) * np.eye(
            1, 1280, dtype=np.float32
        ).reshape(1, 1280, 1, 1)

    spatial, direction = field()
    old = [b.copy() for b in BOXES]
    new, trace = zoom.refine(photo, old, spatial, direction, extract)
    check({"regions": old}, {"regions": new, "multiscale": trace}, photo.size)
    assert old == BOXES and new != old and new[:7] == old[:7]
    assert max(iou(r, [320, 190, 32, 28]) for r in new) > 0.7
    assert calls == [(trace["crops"], 224)] and 1 <= trace["crops"] <= 6
    assert zoom.refine(photo, old, spatial, direction, extract) == (new, trace)


def test_no_zoom_for_flat_or_large_activation_or_incomplete_input():
    spatial, direction = field()

    def unexpected(*args):
        pytest.fail("should not extract features")

    for side, regions, grid in [
        (400, BOXES, spatial * 0),
        (400, BOXES, spatial + np.eye(1, 1280).reshape(1280, 1, 1)),
        (60, BOXES, spatial),
        (400, BOXES[:6], spatial),
    ]:
        result, trace = zoom.refine(
            Image.new("RGBA", (side, side)), regions, grid, direction, unexpected
        )
        assert result == regions and trace["slots"] == [] and trace["crops"] == 0


def test_keep_small_incumbent_and_refuse_weak_or_duplicate(monkeypatch):
    spatial, direction = field()
    im = Image.new("RGBA", (448, 336))
    old = BOXES[:9] + [[0, 220, 24, 24]]
    monkeypatch.setattr(zoom, "_seeds", lambda *args: [(1, old[9])])
    monkeypatch.setattr(
        zoom,
        "_zoom",
        lambda *args: [
            (2.0, old[9]),
            (1.0, [100, 200, 32, 32]),
            (0.94, [102, 201, 32, 32]),
            (0.3, [200, 200, 24, 24]),
        ],
    )
    result, trace = zoom.refine(im, old, spatial, direction, None)
    assert (
        trace["slots"] == [9]
        and result[8] == [100, 200, 32, 32]
        and result[9] == old[9]
    )
    with pytest.raises(ValueError, match="protected"):
        check({"regions": old}, {"regions": result[::-1], "multiscale": trace}, im.size)


def test_snapshot_opt_in_and_blind_restrictions(tmp_path, monkeypatch):
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(tmp_path / "store"))
    path = tmp_path / "test.png"
    Image.new("RGB", (100, 100)).save(path)
    with visual.database(True) as db:
        db.execute(
            "INSERT INTO attention_fit VALUES(?,?,?)",
            (attention.VERSION, 10, json.dumps([0.0] * 40)),
        )
        assert len(visual._fit(db, "auto")) == 2
    with pytest.raises(ValueError, match="trained snapshot"):
        visual.recall(str(path), locator="multiscale", propose_only=True)
    for kwargs in (
        {"label": "cat", "propose_only": True},
        {"box": [0, 0, 20, 20], "propose_only": True},
        {"selector": "decision"},
    ):
        with pytest.raises(ValueError):
            visual.recall(str(path), locator="multiscale", **kwargs)


def test_reserve_is_blind_and_small():
    groups = panels()
    reserve = groups["reserve"]
    assert len(reserve) == 100 and len({r["label"] for r in reserve}) == 10
    for r in reserve:
        w, h = r["size"]
        assert all(b[2] * b[3] < 0.008 * w * h for b in r["boxes"])
        assert r["box"][2] * r["box"][3] >= 0.002 * w * h
