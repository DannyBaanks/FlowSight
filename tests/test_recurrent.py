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


def test_proposal_recovery_is_not_selection(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from recurrent_eval import check, metrics, summary

    regions = [[i * 12, 0, 10, 10] for i in range(10)]
    hit = {
        "label": "ave",
        "box": regions[0],
        "scene": False,
        "rank_score": 0.6,
        "id": 1,
    }
    photo = {
        "id": 1,
        "label": "ave",
        "box": [30, 40, 20, 20],
        "boxes": [[30, 40, 20, 20]],
        "size": [120, 100],
    }
    base = {"regions": regions, "parts": {}, "linked": {}, "hits": [hit]}
    trace = {
        "changed": False,
        "frames": [[20, 20, 50, 50]],
        "global": [[0, 30, 10, 10]],
        "proposals": [{"box": photo["box"]}],
    }
    result = base | {"recurrent": trace}
    check(base, result)
    row = metrics(photo, base, result)
    assert row["expanded"] and row["matched_zoom"] and not row["matched_global"]
    assert not row["original"] and not row["after"]
    assert summary([row])["new_boxes"] == [1] and summary([row])["new_joint"] == []
    trace.update(
        changed=True, chosen=0, previous=regions[0], candidates=[{"index": 0, "id": 2}]
    )
    result["hits"] = [hit | {"box": photo["box"], "id": 2}]
    check(base, result)
    assert summary([metrics(photo, base, result)])["new_joint"] == [1]
    result["hits"][0]["label"] = "gato"
    with pytest.raises(ValueError, match="baseline drift"):
        check(base, result)
