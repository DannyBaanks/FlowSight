import json

import numpy as np
import pytest
from PIL import Image

import flowsight_box_encoder as enc
import flowsight_mcp as mcp
import flowsight_memory as visual
import flowsight_pairwise as rank
from bench.pairwise_train import fit


def test_pairwise_model_and_unknown_class():
    x = np.zeros((2, len(enc.FIELDS)))
    labels, params = rank.model()
    assert len(labels) == 8 and not params.flags.writeable
    assert rank.decide(x, "sin ejemplos", 1) == (
        None,
        1,
        {"reason": "unsupported_label"},
    )
    assert rank.decide(x, labels[0], 1)[1] == 1


def test_weight_integrity(tmp_path, monkeypatch):
    path = tmp_path / "corrupt.json"
    path.write_text("{}")
    rank.model.cache_clear()
    monkeypatch.setattr(rank, "WEIGHTS", path)
    with pytest.raises(ValueError, match="checksum"):
        rank.model()


def test_train_opposite_preferences_with_equal_photo_weights():
    x = np.zeros((3, len(enc.FIELDS)))
    x[:, 0] = [0, 1, 2]
    groups = [
        (0, x, np.array([True, False, False]), 1, "ave"),
        (1, x, np.array([False, False, True]), 1, "gato"),
    ]
    labels, params, n, pairs = fit(groups)
    assert (n, pairs) == (2, 4)
    for name, expected in (("ave", 0), ("gato", 2)):
        assert rank.score(x, name, labels, params).argmax() == expected
    with pytest.raises(ValueError, match="no informative"):
        fit([(0, x, np.zeros(3, dtype=bool), 1, "ave")])


def test_ranked_reuses_gates_and_keeps_previous_hit(monkeypatch):
    boxes = [[0, 0, 10, 10], [10, 10, 20, 20], [12, 12, 21, 21]]
    old = {
        "box": boxes[0],
        "label": "ave",
        "id": 1,
        "rank_score": 0.5,
        "scene": False,
        "same_image": False,
    }
    row = dict.fromkeys(enc.FIELDS[:5], 0.2) | {"id": 1, "index": 0}
    result = {
        "hits": [old],
        "regions": boxes[:1],
        "guided": {"candidates": [row]},
        "recurrent": {
            "proposals": [{"box": b, "scale": 1} for b in boxes[1:]],
            "candidates": [row | {"index": i, "id": i + 2} for i in range(2)],
        },
    }
    candidate = old | {
        "id": 2,
        "box": boxes[1],
        "similarity": 0.67891,
        "rank_score": 0.4,
    }

    def review():
        return enc.review(result, (50, 50), {}, {0: candidate}, ranker=rank)

    scores = np.array([0.0, 1.0, 0.0])
    monkeypatch.setattr(rank, "score", lambda *args: scores)
    assert review()["reason"] == "keep"
    scores[:] = [0.0, 1.5, 1.48]
    assert review()["reason"] == "tie"
    assert result["hits"] == [old]
    scores[2] = 0.0
    candidate["label"] = "otro"
    with pytest.raises(ValueError, match="inconsistent"):
        review()
    candidate["label"] = "ave"
    trace = review()
    assert trace["changed"] and trace["previous_hit"] == old
    assert trace["verification"] == "PENDING"
    assert result["hits"] == [candidate | {"similarity": 0.6789, "rank_score": 0.5}]
    for key in ("scene", "same_image"):
        result["hits"] = [old | {key: True}]
        assert review()["reason"] == "no_contest"


def test_ranked_blind_and_no_user_hints(tmp_path, monkeypatch):
    path = str(tmp_path / "photo.png")
    Image.new("RGB", (90, 90), "blue").save(path)
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(tmp_path / "memory"))
    monkeypatch.setattr(
        visual, "locate", lambda im, loc: ([[0, 0, 20, 20]], {"locator": loc})
    )
    args = {"selector": "ranked", "locator": "multiscale"}
    blind = json.loads(mcp.visual_recall(path, propose_only=True, **args))
    assert blind == visual.recall(path, propose_only=True, locator="multiscale")
    for extra in ({"label": "gato"}, {"box": [0, 0, 10, 10]}, {"locator": "grid"}):
        with pytest.raises(ValueError, match="unlabeled"):
            visual.recall(path, **(args | extra))
    assert not visual.folder().exists()
