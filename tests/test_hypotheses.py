import json

import numpy as np
import pytest
from PIL import Image

import flowsight_box_encoder as enc
import flowsight_mcp as mcp
import flowsight_memory as visual


def test_calibration_counts_photos_and_protects_ties():
    _, cells = enc.model()
    x = np.zeros((3, len(enc.FIELDS)))
    scores = np.array([0.0, 1.1, 0.5])
    assert enc.decide(x, scores, 0, cells)[0] == 1
    x[1, 1] = 0.1
    assert enc.decide(x, scores, 0, cells)[0] == 0
    assert enc.decide(x, scores, 0, [(11, 11, 0)] * 6)[0] == 0
    assert enc.decide(x, scores, 0, [(20, 2, 2)] * 6)[0] == 0
    scores[2] = 1.09
    assert enc.decide(x, scores, 0, cells)[1]["reason"] == "tie"


def test_review_uses_only_gated_candidates(monkeypatch):
    boxes = [[0, 0, 10, 10], [20, 20, 30, 30], [0, 0, 100, 100]]
    old = {
        "box": boxes[0],
        "id": 4,
        "label": "ave",
        "rank_score": 0.66,
        "same_image": False,
        "scene": False,
    }
    row = dict.fromkeys(enc.FIELDS[:5], 0.3) | {"id": 4, "index": 0}
    result = {
        "hits": [old],
        "regions": [boxes[0], boxes[2]],
        "guided": {"candidates": [row]},
        "recurrent": {
            "proposals": [{"box": boxes[1], "scale": 1}],
            "candidates": [row | {"id": 5}],
        },
    }
    assert len(enc.candidates(result)) == 2
    monkeypatch.setattr(enc, "logits", lambda x, params: np.array([0.0, 2.0]))
    candidate = old | {
        "box": boxes[1],
        "id": 5,
        "rank_score": 0.55,
        "similarity": 0.73333,
    }
    with pytest.raises(ValueError, match="inconsistent"):
        enc.review(result, (100, 100), {}, {0: candidate | {"label": "otro"}})
    trace = enc.review(result, (100, 100), {}, {0: candidate})
    assert trace["changed"] and trace["verification"] == "PENDING"
    assert result["hits"] == [candidate | {"rank_score": 0.66, "similarity": 0.7333}]
    for key in ("same_image", "scene"):
        result["hits"] = [old | {key: True}]
        assert enc.review(result, (100, 100), {}, {})["reason"] == "no_contest"


def test_blind_mode_and_mcp(tmp_path, monkeypatch):
    path = str(tmp_path / "image.png")
    Image.new("RGB", (90, 90), "green").save(path)
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(
        visual, "locate", lambda im, loc: ([[0, 0, 30, 30]], {"locator": loc})
    )
    args = {"locator": "multiscale", "selector": "hypotheses"}
    blind = json.loads(mcp.visual_recall(path, propose_only=True, **args))
    assert blind == visual.recall(path, propose_only=True, locator="multiscale")
    for extra in ({"label": "ave"}, {"box": [0, 0, 10, 10]}, {"locator": "grid"}):
        with pytest.raises(ValueError, match="unlabeled"):
            visual.recall(path, **(args | extra))
    assert not visual.folder().exists()


def test_corrupt_weights(tmp_path, monkeypatch):
    path = tmp_path / "encoder.json"
    path.write_text("{}")
    monkeypatch.setattr(enc, "WEIGHTS", path)
    enc.model.cache_clear()
    with pytest.raises(ValueError, match="checksum"):
        enc.model()
