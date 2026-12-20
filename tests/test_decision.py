"""Offline controls for final box ranking and per-snapshot isolation."""

import sqlite3
import sys
from pathlib import Path
import numpy as np
import pytest

import flowsight_decision as decision
import flowsight_memory as vm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from decision_eval import check

SIZE = (100, 100)
BOXES = {
    1: {"box": [0, 0, 70, 70]},
    4: {"box": [5, 5, 40, 40]},
    9: {"box": [20, 20, 30, 30]},
}


def pick(scores, boxes=BOXES):
    return decision.choose(boxes, 1, SIZE, np.asarray(scores)[:, None], np.ones(1))


def test_sparse_candidate_ids_and_margin_guards():
    assert pick([0.1, 0.3, 0.15])[0] == 4
    for scores, reason in [
        ([0.1, 0.16, 0.11], "insufficient_gain"),
        ([0.1, 0.3, 0.29], "ambiguous"),
    ]:
        winner, info = pick(scores)
        assert winner == 1 and not info["changed"] and info["reason"] == reason
    assert (
        pick([0.1, 0.4, 0.2], {**BOXES, 1: {"box": [0, 0, 12, 10]}})[1]["reason"]
        == "small_object"
    )
    assert (
        pick([0.1, 0.4, 0.2], {**BOXES, 4: {"box": [0, 0, 100, 100]}})[1]["reason"]
        == "full_frame"
    )
    with pytest.raises(ValueError):
        pick([0.1, np.nan, 0.3])


def test_photo_level_fit_and_invalidation():
    x = np.zeros((3, 25))
    x[:, 0] = [0, 0.5, 1]
    y = np.array([0, 0.2, 0.95])
    with pytest.raises(ValueError):
        decision.fit([(x, y)] * 7)
    w = decision.fit([(x + i, y) for i in range(10)])
    assert w[0] > 0 and np.allclose(w[1:], 0.0)
    db = sqlite3.connect(":memory:")
    try:
        with pytest.raises(ValueError, match="trained"):
            decision.fitted(db)
        db.execute("CREATE TABLE decision_fit(version TEXT, weights BLOB)")
        db.execute(
            "INSERT INTO decision_fit VALUES(?,?)",
            (decision.VERSION, w.astype("<f8").tobytes()),
        )
        np.testing.assert_allclose(decision.fitted(db), w)
        db.execute(
            "UPDATE decision_fit SET weights=?", (np.full(25, np.nan).tobytes(),)
        )
        with pytest.raises(ValueError, match="invalid"):
            decision.fitted(db)
        vm._invalidate(db)
        with pytest.raises(ValueError, match="stale"):
            decision.fitted(db)
    finally:
        db.close()


def test_evaluation_rejects_label_or_proposal_drift():
    hit = dict(
        label="ave", scene=False, same_image=False, box=BOXES[1]["box"], rank_score=0.75
    )
    a = dict(regions=[c["box"] for c in BOXES.values()], hits=[hit])
    b = dict(
        a,
        hits=[dict(hit, box=BOXES[4]["box"])],
        decision={
            "previous": hit["box"],
            "challenger": BOXES[4]["box"],
            "changed": True,
        },
    )
    check(a, b)
    with pytest.raises(ValueError, match="class"):
        check(a, dict(b, hits=[dict(hit, label="gato")]))
    with pytest.raises(ValueError, match="drift"):
        check(a, dict(b, regions=[]))
    with pytest.raises(ValueError, match="transition"):
        check(a, dict(b, hits=[dict(hit, box=[4, 4, 5, 5])]))


@pytest.mark.parametrize("slot", [1, 4])
def test_three_edges_protect_against_clipping_or_expansion(slot):
    boxes = {**BOXES, slot: {"box": [0, 0, 100, 80]}}
    winner, trace = pick([0.1, 0.6, 0.2], boxes)
    assert winner == 1 and trace["reason"] == "frame_boundary"
