"""Offline tests for the opt-in proposal selector."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import flowsight_coverage as coverage
import flowsight_memory as visual
import flowsight_attention as attention

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import coverage_train as train


def test_occupancy_and_overlap():
    refs = [[0, 0, 70, 140]]
    mask = train.occupancy((140, 140), refs).reshape(14, 14)
    assert np.all(mask[:, :7] == 1)
    assert np.all(mask[:, 7:] == 0)
    np.testing.assert_allclose(
        train.overlaps(
            np.array([[0, 0, 140, 140], [0, 0, 70, 140], [70, 0, 70, 140]]), refs
        ),
        [0.5, 1, 0],
    )
    with pytest.raises(ValueError, match="distinct"):
        train.fit([{"sha256": "a"}] * 5, None)


def test_displace_one_weak_tail_only():
    boxes = [[i * 50, 0, 40, 40] for i in range(8)] + [
        [0, 100, 200, 150],
        [220, 100, 200, 150],
    ]
    extra = [300, 300, 100, 100]
    candidates = np.array(boxes + [extra])
    scores = np.array([0.5] * 8 + [0.4, 0.2, 0.8])
    assert coverage.choose(boxes, candidates, scores, (500, 500), 0.1) == boxes[:9] + [
        extra
    ]
    assert coverage.choose(boxes, candidates, scores, (500, 500), 0.7) == boxes
    assert coverage.choose(boxes[:9], candidates, scores, (500, 500), 0.1) == boxes[:9]
    tiny = boxes[:9] + [[220, 100, 20, 20]]
    assert (
        coverage.choose(tiny, np.array(tiny + [extra]), scores, (500, 500), 0.1) == tiny
    )
    scores[-1] = np.nan
    with pytest.raises(ValueError):
        coverage.choose(boxes, candidates, scores, (500, 500), 0.1)


def test_blind_and_explicit_only(tmp_path, monkeypatch):
    home = tmp_path / "reference"
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(home))
    with visual.database(True) as db:
        db.execute(
            "INSERT INTO attention_fit VALUES(?,?,?)",
            (attention.VERSION, 10, json.dumps([0.0] * 40)),
        )
    original = train.snapshot(home)[0]
    with visual.database() as db:
        with pytest.raises(ValueError, match="trained snapshot"):
            visual._fit(db, "coverage")
    alt = tmp_path / "candidate"
    train.install(home, alt, (np.zeros(1281), np.zeros(22)), dict(reference=original))
    assert train.snapshot(home)[0] == original
    with pytest.raises(FileExistsError):
        train.install(home, alt, (), dict(reference=original))
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(alt))
    with visual.database() as db:
        assert len(visual._fit(db, "learned")) == len(visual._fit(db, "auto")) == 2
        assert len(visual._fit(db, "coverage")) == 3
    with visual.database(True) as db:
        db.execute("UPDATE coverage_fit SET ranker=?", (b"bad",))
        with pytest.raises(ValueError):
            coverage.fitted(db)
        visual._invalidate(db)
        with pytest.raises(ValueError, match="stale"):
            coverage.fitted(db)


def test_constant_map_preserves_baseline():
    size = (560, 560)
    spatial = np.zeros((1280, 14, 14), np.float32)
    reg = attention.rank(size, np.zeros((len(attention.lattice()), 1)), np.zeros(1))
    assert coverage.refine(reg, size, spatial, (np.zeros(1281), np.zeros(22))) == reg


def test_cross_fitted_ranker_learns_without_class_names():
    rows = [
        {"sha256": str(i), "size": [560, 560], "boxes": [[i * 40, 80, 160, 240]]}
        for i in range(6)
    ]

    def load(row):
        mask = train.occupancy(row["size"], row["boxes"]).reshape(14, 14)
        grid = np.zeros((1280, 14, 14), np.float32)
        grid[0] = mask
        grid[1] = 1 - mask
        return grid

    direction, ranker = train.fit(rows, load, folds=3)
    query = {"size": [560, 560], "boxes": [[360, 80, 160, 240]]}
    boxes, x = coverage.windows(query["size"], load(query), direction)
    scores = x @ ranker[:-1] + ranker[-1]
    overlaps = train.overlaps(boxes, query["boxes"])
    assert direction.shape == (1281,) and ranker.shape == (22,)
    assert overlaps[scores.argmax()] >= 0.5
