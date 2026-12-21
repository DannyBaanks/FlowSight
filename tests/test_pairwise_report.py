from pathlib import Path

import pytest


@pytest.fixture
def reports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import pairwise_report

    return pairwise_report


def test_partition_failing_stages_and_escape_html(reports):
    row = {"name": True, "expanded": True, "after": False}
    assert reports.diagnose(row | {"after": True}, 0.5) == "hit"
    assert reports.diagnose(row | {"name": False}, 0.8) == "class"
    assert reports.diagnose(row | {"expanded": False}, 0.1) == "proposal"
    assert reports.diagnose(row, 0.49) == "filtered"
    assert reports.diagnose(row, 0.5) == "choice"
    assert reports.render([{"label": "</script><script>"}]).count("</script>") == 1


def test_paired_controls_disagree_and_reject_label_drift(reports):
    p = {
        "id": 13,
        "label": "gato",
        "size": [100, 100],
        "box": [10, 10, 40, 40],
        "boxes": [[10, 10, 40, 40]],
    }
    box = p["box"]
    old = {
        "scene": False,
        "same_image": False,
        "id": 1,
        "rank_score": 0.5,
        "label": "gato",
        "box": [0, 0, 10, 10],
    }
    new = old | {"box": box, "id": 2}
    base = {
        "hits": [old],
        "regions": [old["box"], box],
        "guided": {"candidates": [{"index": 0, "id": 1}, {"index": 1, "id": 2}]},
        "recurrent": {"global": [], "proposals": [], "changed": False},
    }
    control = base | {
        "hypotheses": {"verification": "PENDING", "changed": False, "reason": "keep"}
    }
    result = base | {
        "hits": [new],
        "ranked": {
            "verification": "PENDING",
            "changed": True,
            "reason": "replace",
            "chosen": 1,
            "previous_hit": old,
        },
    }
    score = reports.measure(p, base, control, result)
    info = reports.report([score])
    assert info["gains"] == info["vs_hypotheses"]["gains"] == [13]
    assert info["after"] == 1 and info["opportunities"] == 1
    entry = {
        "photo": p,
        "base": base,
        "control": control,
        "result": result,
        "metrics": score,
    }
    assert reports.inspect(entry)[1]["best"] == 1.0
    with pytest.raises(ValueError, match="recorded metrics"):
        reports.inspect(entry | {"metrics": {}})
    with pytest.raises(ValueError, match="changed label"):
        reports.measure(p, base, control, result | {"hits": [new | {"label": "perro"}]})
