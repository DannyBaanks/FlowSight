"""Guided attention cannot change labels, expand search or bypass exclusions."""

import json

import numpy as np
import pytest
from PIL import Image

import flowsight_guided as guided
import flowsight_mcp as mcp
import flowsight_memory as visual
import flowsight_parts as parts


def row(i, activation, coherence=0.2):
    return {
        "index": i,
        "similarity": 0.7,
        "activation": activation,
        "appearance": 0.2,
        "coherence": coherence,
        "support": 8,
        "shuffled": 0.2,
    }


def test_guided_controls():
    rows = [row(0, 0.1), row(1, 0.19, 0.9) | {"appearance": 0.24}]
    assert guided.choose(rows, 0)[:2] == (1, "replace")
    assert guided.choose([rows[0], row(1, 0.8)], 0)[1] == "unconfirmed"
    assert (
        guided.choose([rows[0], rows[1] | {"activation": 0.11}], 0)[1] == "unconfirmed"
    )
    for control in ("appearance", "shuffled"):
        assert guided.choose(rows, 0, control)[0] == 0
    assert guided.choose(rows, 3)[:2] == (3, "outside")
    assert guided.choose(rows + [rows[1] | {"index": 2}], 0)[0] == 0
    assert guided.choose([rows[0], rows[1] | {"support": 1}], 0)[0] == 0
    assert guided.choose([rows[0], row(1, 0.101)], 0)[0] == 0


def test_review_preserves_first_stage(monkeypatch):
    regions = [[i, 1, 20, 20] for i in range(3)]
    candidates = {
        i: {
            "id": i,
            "label": "bird",
            "box": regions[i],
            "similarity": 0.7 + i / 100,
            "rank_score": 0.77,
            "scene": False,
        }
        for i in (0, 1)
    }
    hits = [candidates[0], {"label": "cat"}]

    def measure(*args):
        assert args[-2] == candidates
        return [row(0, 0), row(1, 0.45) | {"appearance": 0.25}]

    monkeypatch.setattr(guided, "measure", measure)

    def run(hits, same=False):
        return guided.review(
            hits, [], (64, 64), None, None, regions, {"bird": ([], candidates)}, same
        )

    new, trace = run(hits)
    assert [h["label"] for h in new] == ["bird", "cat"]
    assert new[0] == candidates[1] and new[1:] == hits[1:]
    assert trace["previous"] == 0 and trace["chosen"] == 1 and trace["changed"]
    assert run(hits, True)[0] == hits
    assert run([])[0] == []
    for hit in [hits[0] | {"scene": True}, hits[0] | {"box": [0, 0, 64, 64]}]:
        assert run([hit])[0] == [hit]


def test_veto_and_shuffle():
    def grid(offset):
        g = np.zeros((1280, 7, 7), np.float32)
        for i, j in enumerate(parts.ZONES):
            g[offset + j, i // 7, i % 7] = 1
        return g

    records = [
        (i, str(i), str(i // 3), parts.encode(grid(i // 3 * 10)), bytes([100] * 49))
        for i in range(6)
    ]
    regions = [[0, 0, 24, 24], [4, 4, 28, 28]]
    args = (
        records,
        "0",
        (32, 32),
        grid(0),
        [grid(0), grid(0)],
        regions,
        {1: {"id": 2, "similarity": 0.76}},
    )
    rows = guided.measure(*args, True)
    assert len(rows) == 1 and rows[0]["index"] == 1
    assert rows[0]["coherence"] > rows[0]["shuffled"]
    assert rows == guided.measure(*args, True)
    assert guided.measure(*args, False) == [
        {k: v for k, v in rows[0].items() if k not in ("graph", "shuffled")}
    ]
    assert guided.measure(records, "missing", *args[2:], False) == []


def test_blind_mcp_only(tmp_path, monkeypatch):
    path = str(tmp_path / "q.png")
    Image.new("RGB", (64, 64), "red").save(path)
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(tmp_path / "empty"))
    for kwargs in ({"label": "cat"}, {"box": [0, 0, 32, 32]}):
        with pytest.raises(ValueError, match="unlabeled"):
            visual.recall(path, selector="guided", locator="multiscale", **kwargs)
    assert mcp.visual_recall(path, selector="guided").startswith("DENY")
    monkeypatch.setattr(
        visual, "locate", lambda im, locator: ([[0, 0, 32, 32]], {"locator": locator})
    )
    proposal = json.loads(
        mcp.visual_recall(
            path, selector="guided", locator="multiscale", propose_only=True
        )
    )
    assert proposal["hits"] == [] and "guided" not in proposal
    assert not visual.folder().exists()


def test_paired_budget_and_counts(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from guided_eval import measure, paired, report

    regions = [[i * 10, 0, 10, 10] for i in range(10)]
    hit = {"label": "cat", "box": regions[0], "scene": False, "rank_score": 0.8}
    base = {"regions": regions, "hits": [hit]}
    candidates = [row(0, 0.1), row(1, 0.8) | {"appearance": 0.25}]
    trace = {"changed": True, "candidates": candidates, "previous": 0, "chosen": 1}
    result = base | {"guided": trace, "hits": [hit | {"box": regions[1]}]}
    paired(base, result)
    with pytest.raises(ValueError, match="label"):
        paired(base, result | {"hits": [hit | {"label": "bird"}]})
    with pytest.raises(ValueError, match="first stage"):
        paired(base, result | {"regions": regions[::-1]})
    entries = []
    for idx, ref in enumerate([regions[1], regions[0], [0, 20, 10, 10]]):
        p = {"id": idx, "box": ref, "boxes": [ref], "size": [100, 100], "label": "cat"}
        entries.append(measure({"photo": p, "base": base, "result": result}))
    summary = report(entries)
    assert summary["available"] == summary["eligible"] == 2
    assert summary["guided"]["gain"] == [0]
    assert summary["guided"]["loss"] == [1]
    assert summary["guided"]["joint"] == summary["parts"]["joint"] == 1
