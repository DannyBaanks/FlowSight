import json

import numpy as np
import pytest
from PIL import Image

import flowsight_mcp as mcp
import flowsight_memory as visual
import flowsight_recurrent as rec


def test_peak_and_projection_at_image_edges():
    heat = np.zeros((14, 14), np.float32)
    heat[0, 0] = 1
    heat[-1, -1] = 0.9
    frames = rec.focus((300, 250), heat)
    assert len(frames) == 2 and frames[0][:2] == [0, 0]
    x, y, w, h = frames[-1]
    assert x + w == 300 and y + h == 250
    boxes = rec.components(heat, frames[-1])
    assert boxes
    for _, (u, v, a, b) in boxes:
        assert u >= x and v >= y and u + a <= 300 and v + b <= 250 and min(a, b) >= 8
    assert rec.focus((31, 200), heat) == []
    assert rec.focus((300, 250), np.ones_like(heat)) == []


def test_zoom_is_bounded_and_uses_new_pixels():
    im = Image.new("RGBA", (280, 280), "red")
    grid = np.zeros((1280, 14, 14), np.float32)
    grid[0, 0, 0] = 1
    weights = np.zeros(1281)
    weights[0] = 1

    def extract(crops, size):
        assert size == 448 and len(crops) == 1 and crops[0].width < im.width
        local = np.zeros_like(grid)
        local[0, 5:9, 6:10] = 1
        return [local]

    regions = [[0, 0, 20, 20]]
    trace = rec.search(im, grid, weights, None, regions, extract, True)
    assert len(trace["frames"]) == 1 and 0 < len(trace["proposals"]) <= 6
    assert any(p["scale"] == 1 and p["box"][0] > 0 for p in trace["proposals"])
    assert len(trace["global"]) <= len(trace["proposals"])
    assert all(rec.iou(p["box"], regions[0]) < 0.65 for p in trace["proposals"])
    assert trace == rec.search(im, grid, weights, None, regions, extract, True)
    with pytest.raises(ValueError, match="invalid feature"):
        rec.heatmap(grid * float("nan"), weights, None)


def test_selection_preserves_strong_objects_and_negative_gates():
    old = {
        "activation": 0.05,
        "appearance": 0.32,
        "similarity": 0.66,
        "coherence": 0.21,
    }
    candidate = old | {
        "index": 0,
        "activation": 0.31,
        "appearance": 0.39,
        "support": 7,
        "similarity": 0.71,
    }
    box = [0, 0, 90, 90]
    small = [10, 10, 16, 16]
    assert rec.choose(old, [candidate], box, [small]) == (0, "replace")
    assert rec.choose(old, [], box, []) == (None, "veto")
    assert rec.choose(old, [candidate | {"support": 2}], box, [small])[0] is None
    assert rec.choose(old, [candidate | {"similarity": 0.66}], box, [small])[0] is None
    assert (
        rec.choose(old, [candidate, candidate | {"index": 1}], box, [small, small])[1]
        == "tie"
    )
    assert (
        rec.choose(
            old | {"activation": 0.25, "appearance": 0.6}, [candidate], box, [small]
        )[1]
        == "protected"
    )


def test_no_leak_to_proposals_or_repeated_photo(tmp_path, monkeypatch):
    im = Image.new("RGB", (90, 90), "green")
    path = str(tmp_path / "query.png")
    im.save(path)
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(
        visual, "locate", lambda im, loc: ([[0, 0, 30, 30]], {"locator": loc})
    )
    params = {"selector": "recurrent", "locator": "multiscale"}
    assert json.loads(
        mcp.visual_recall(path, propose_only=True, **params)
    ) == visual.recall(path, locator="multiscale", propose_only=True)
    for extra in ({"label": "ave"}, {"box": [1, 1, 10, 10]}, {"locator": "grid"}):
        with pytest.raises(ValueError, match="unlabeled"):
            visual.recall(path, **(params | extra))
    assert (
        rec.review(
            im, {"parts": {"reason": "same_image"}}, None, None, None, None, None
        )["reason"]
        == "same_image"
    )
    assert not visual.folder().exists()
