import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

import flowsight_adaptive as search
import flowsight_memory as visual
from bench.adaptive_train import targets
from flowsight_relations import iou


def field():
    spatial = np.zeros((1280, 14, 14), np.float32)
    spatial[0, 8, 10] = 1
    direction = np.zeros(1281)
    direction[0] = 1
    return spatial, direction


def test_find_square_without_hint_and_preserve_slots(monkeypatch):
    spatial, d = field()
    monkeypatch.setattr(search, "model", lambda: (d, d))
    im = Image.new("RGBA", (448, 336), "#222")
    ref = [320, 190, 32, 28]
    ImageDraw.Draw(im).rectangle((320, 190, 351, 217), fill="#eee")
    original = [[i * 36, 0, 96, 88] for i in range(9)] + [[0, 210, 15, 14]]
    calls = []

    def extract(crops, size):
        calls.append((len(crops), size))
        grids = np.zeros((len(crops), 1280, 7, 7), dtype=np.float32)
        grids[:, 0, 3, 3] = 1
        return grids

    new, trace = search.refine(im, original, spatial, d, extract)
    assert all(size == search.ZOOM for _, size in calls)
    assert sum(n for n, _ in calls) == trace["crops"] <= search.MAX_CROPS
    assert trace["slots"] and set(trace["slots"]) <= {8, 9}
    assert new[:7] == original[:7] and new[-1] == original[-1]
    assert len(new) == len(original) == 10 and new != original
    assert max(iou(b, ref) for b in new) > 0.5
    assert search.refine(im, original, spatial, d, extract) == (new, trace)
    json.dumps(trace, allow_nan=False)


def test_bounds_and_diverse_peaks():
    grid, d = field()
    grid[0, ::3, ::3] = 1
    grid[0, -1, -1] = 1
    for w, h in ((600, 360), (260, 700), (480, 480)):
        frames = search.focus((w, h), grid, d)
        assert len(frames) == 6
        for i, (frame, _) in enumerate(frames):
            x, y, a, b = frame
            assert 0 <= x < x + a <= w and 0 <= y < y + b <= h
            assert all(iou(frame, prev) < 0.55 for prev, _ in frames[:i])
    with pytest.raises(ValueError):
        search.zoom_heat(np.full((1280, 7, 7), np.nan), d)


def test_skip_weak_or_protected_cases():
    grid, d = field()
    im = Image.new("RGBA", (420, 310))

    def fail(*args):
        pytest.fail("unexpected zoom")

    for regions, spatial in (
        ([[0, 0, 10, 10]] * 10, grid),
        ([[0, 0, 120, 120]] * 10, grid * 0),
        ([], grid),
    ):
        result, trace = search.refine(im, regions, spatial, d, fail)
        assert trace["crops"] == 0 and result == regions
    assert (
        search.candidates(im, [0, 0, 100, 100], np.zeros((7, 7), np.float32), 1) == []
    )


def test_training_ignores_labels_and_large_boxes():
    p = {"size": [300, 300], "boxes": [[100, 100, 90, 90]], "label": "ave"}
    assert not targets(p).any()
    p["boxes"].append([50, 60, 18, 18])
    assert targets(p).max() > 0.5
    assert np.array_equal(targets(p), targets(p | {"label": "gato"}))


def test_check_weights_and_missing_snapshot(tmp_path, monkeypatch):
    assert search.model().shape == (2, 1281)
    search.model.cache_clear()
    path = tmp_path / "bad.json"
    path.write_text("[]")
    monkeypatch.setattr(search, "WEIGHTS", path)
    with pytest.raises(ValueError, match="checksum"):
        search.model()
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(tmp_path / "memory"))
    with pytest.raises(ValueError, match="confirmed"):
        visual.locate(Image.new("RGBA", (300, 300)), "adaptive")
