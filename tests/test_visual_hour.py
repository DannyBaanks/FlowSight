"""Offline checks for the one-hour batch runner. Never make provider requests."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import visual_hour as h


def sample():
    return {
        "id": 1,
        "label": "ave",
        "box": [10, 10, 40, 40],
        "boxes": [[10, 10, 40, 40]],
        "size": [100, 100],
    }


def vote(label="ave", box=(100, 100, 500, 500)):
    return {"receipt": "ok", "text": json.dumps([{"label": label, "xyxy": box}])}


def test_native_gate():
    r = sample()
    assert h.approve(r, [vote(), vote()]) == ("accepted", r["box"])
    assert h.approve(r, [vote(), vote("gato")])[0] == "disagreement"
    bad = vote(box=(600, 600, 1000, 1000))
    assert h.approve(r, [vote(), bad])[0] == "disagreement"
    assert h.approve(r, [bad, bad])[0] == "reference"
    assert h.approve(r, [vote(), {}])[0] == "missing"
    assert h.approve(r, [vote(), vote() | {"text": "invented"}])[0] == "invalid"
    assert h.approve(r, [vote("gato")] * 2)[0] == "both_missed"
    scene = r | {"label": "playa", "box": None, "boxes": [], "captions": ["one", "two"]}
    votes = [vote("playa", (0, 0, 1000, 1000))] * 2
    assert h.approve(scene, votes) == ("accepted", None)
    assert h.approve(scene | {"captions": []}, votes)[0] == "reference"


def test_anonymous_batch_lifetime():
    with pytest.raises(ValueError), h.pixels(b"transient") as path:
        assert Path(path).read_bytes() == b"transient"
        raise ValueError("interrupted")
    assert not Path(path).exists()


def test_measures_and_token_denominators():
    r = sample()
    z = {"regions": [r["box"]], "hits": []}
    assert h.metrics(r, z, "attention") == {"region": 1, "any10": 1}
    z["hits"] = [{"box": r["box"], "label": "gato", "scene": False}]
    assert h.metrics(r, z, "both") == {"region": 1, "name": 0, "joint": 0}
    z["hits"][0]["same_image"] = True
    with pytest.raises(ValueError):
        h.metrics(r, z, "rag")

    def score(i, hit):
        return {"id": i, "label": "ave", "metrics": {"both": {"joint": hit}}}

    a = [score(1, 0), score(2, 0), score(3, 1)]
    b = [score(2, 1), score(3, 0), score(1, 1)]
    delta = h.transitions(a, b)
    assert delta["both"]["joint"] == {"gain": [2, 1], "lost": [3]}
    assert h.aggregate(b)["ave"]["both"]["joint"] == [2, 3]
    assert h.efficiency(delta, 500, 0)["tokens_per_net_hit"] == 500
    assert h.efficiency(delta, 500, 1)["tokens_per_net_hit"] is None
    assert h.efficiency(h.transitions(a, a), 500, 0)["tokens_per_net_hit"] is None
    assert h.tokens({"prompt_tokens": 10, "completion_tokens": 5}) == 15
    assert h.tokens({"total_tokens": 0}) is None
    assert h.tokens({}) is None


def test_prediction_before_teaching_and_holdout(tmp_path, monkeypatch):
    run = h.Run(tmp_path)
    run.number = 1
    calls = []

    async def predict(owner, provider, row, data):
        calls.append(("native", row["id"]))
        return vote()

    async def audit(*args):
        calls.append(("audit", None))

    async def mcp(tool, **kw):
        k = int(Path(kw["image_path"]).read_bytes())
        calls.append((tool, k))
        if tool == "teach":
            assert kw["confirmed"] and kw["box"] == sample()["box"]
            return {"status": "TAUGHT", "id": k}
        assert "label" not in kw and "box" not in kw
        return {"regions": [sample()["box"]], "hits": []}

    monkeypatch.setattr(run, "native", predict)
    monkeypatch.setattr(run, "request", audit)

    async def scenario():
        watch = [(sample() | {"id": 11}, b"11")]
        run.initial = run.last = await run.check(mcp, watch, "initial")
        items = [(sample() | {"id": i}, str(i).encode()) for i in range(1, 11)]
        await run.batch(None, [1, 2], mcp, items, watch)
        run.status("test")

    asyncio.run(scenario())
    assert [k for kind, k in calls if kind == "teach"] == list(range(1, 11))
    assert (
        calls.index(("teach", 1))
        > calls.index(("audit", None))
        > calls.index(("recall", 10))
    )
    assert (
        json.loads((tmp_path / "batches.jsonl").read_text())["counts"]["TAUGHT"] == 10
    )
    previous = "0" * 64
    for raw in (tmp_path / "events.jsonl").read_bytes().splitlines():
        assert json.loads(raw)["previous"] == previous
        previous = h.digest(raw)
    assert (
        json.loads((tmp_path / "status.json").read_text())["last_event_sha256"]
        == previous
    )


def test_deadline_keeps_final_images_sealed_and_separates_memories(
    tmp_path, monkeypatch
):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    import hour_report

    run = h.Run(tmp_path)
    sequence = []

    class Dummy:
        def __init__(self, *args, **kwargs):
            pass

        def configured(self):
            return True

    fake = SimpleNamespace(
        MODELS=["a", "b"],
        Provider=Dummy,
        ProviderNetworkOwner=Dummy,
        WorkspaceAuthority=Dummy,
        _register_saved_key_reader=lambda root: None,
    )
    monkeypatch.setitem(sys.modules, "attention_teachers", fake)

    @asynccontextmanager
    async def client(path):
        async def call(tool, **args):
            key = int(Path(args["image_path"]).read_bytes())
            sequence.append((path.name, key))
            assert tool == "recall"
            return {"regions": [sample()["box"]], "hits": []}

        yield call

    monkeypatch.setattr(h, "client", client)
    monkeypatch.setattr(h, "read_rows", lambda _: [])
    monkeypatch.setattr(h, "get_bytes", lambda *a: b"{}")
    rows = [sample() | {"id": i} for i in range(40)]
    monkeypatch.setattr(h, "pool", lambda *a: (rows[:20], rows[20:30], rows[30:]))

    async def download(group):
        return [(r, str(r["id"]).encode()) for r in group]

    monkeypatch.setattr(run, "download", download)
    timeout = asyncio.timeout
    monkeypatch.setattr(h.asyncio, "timeout", lambda seconds: timeout(0.02))

    async def loop(*args):
        assert all(k >= 20 for _, k in sequence)
        await asyncio.sleep(2)

    monkeypatch.setattr(run, "loop", loop)
    asyncio.run(run.execute(tmp_path / "isolated"))
    for name in ("learner", "frozen"):
        assert {v for group, v in sequence if group == name and v < 20} == set(
            range(20)
        )
    assert run.final["before"] == run.final["after"]
    assert hour_report.analyze(tmp_path)["done"]
