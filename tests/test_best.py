"""Best values found so far (``runmon.best``).

  - The tracker keeps only improvements (max and min mode), ignores NaN / non-numbers,
    and throttles events per key while always sending the latest best.
  - The board keeps the best per item and per group; worse late events change nothing.
  - In the hub: ``best`` reaches the snapshot / ``status.json``; pending values are sent at stop.
  - From real worker processes: bests of several shards reach the hub's board.
  - Off: a no-op.
  - The terminal view renders the board.
"""

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import runmon
from runmon.best import BestBoard, BestTracker
from runmon.hub import Hub, HubConfig


def _cfg(**kw):
    base = dict(sample_s=0.05, drain_s=0.02, status_s=0.05, heartbeat_s=3600, walltime_check_s=3600,
                worker_tail_s=0.05, cores=10**6, mem_low_frac=0.0, disk_low_mb=0.0)
    base.update(kw)
    return HubConfig(**base)


def _wait(cond, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_tracker_improvements_and_throttle():
    sent = []
    t = BestTracker(sent.append, min_gap=3600)
    assert t.update("delta", -0.5, "cmf", "s1")
    assert not t.update("delta", -0.7, "cmf", "s1")            # worse
    assert not t.update("delta", float("nan"), "cmf", "s1")
    assert not t.update("delta", "oops", "cmf", "s1")
    assert t.update("delta", -0.2, "cmf", "s1")                # better, but throttled
    assert t.update("delta", -0.1, "cmf", "s1")
    assert [e["f"]["value"] for e in sent] == [-0.5]
    t.flush()                                                  # gap not passed: still pending
    assert len(sent) == 1
    t.flush(force=True)
    assert [e["f"]["value"] for e in sent] == [-0.5, -0.1]     # the latest best, once
    assert sent[-1]["kind"] == "best" and sent[-1]["level"] == "DEBUG"
    assert t.update("delta", -0.9, "cmf", "s2")                # another item: its own key
    assert len(sent) == 3


def test_tracker_min_mode():
    sent = []
    t = BestTracker(sent.append, min_gap=0)
    t.update("loss", 3.0, mode="min")
    assert not t.update("loss", 4.0, mode="min")
    assert t.update("loss", 1.0, mode="min")
    assert [e["f"]["value"] for e in sent] == [3.0, 1.0]


def _event(value, item, group="cmf A", mode="max", ts=1.0):
    return {"kind": "best", "ts": ts, "pid": 1,
            "f": {"name": "delta", "group": group, "item": item, "value": value, "mode": mode}}


def test_board():
    b = BestBoard()
    b.add(_event(-0.5, "s1"))
    b.add(_event(0.02, "s2"))
    b.add(_event(-0.6, "s1"))                                  # late, worse: ignored
    b.add(_event(-0.3, "s1"))
    b.add(_event(-0.9, "s1", group="cmf B"))
    snap = {g["group"]: g for g in b.snapshot()}
    assert [(it["item"], it["value"]) for it in snap["cmf A"]["items"]] == [("s1", -0.3), ("s2", 0.02)]
    assert snap["cmf A"]["best"]["item"] == "s2" and snap["cmf B"]["best"]["value"] == -0.9


def test_hub_board_and_status(tmp_path):
    h = Hub(str(tmp_path / "run"), "t", _cfg(best_gap_s=3600)).start()
    try:
        h.best_tracker.update("delta", -0.4, "cmf A", "shard 1")
        h.best_tracker.update("delta", 0.1, "cmf A", "shard 2")
        h.best_tracker.update("delta", 0.3, "cmf A", "shard 2")     # throttled until stop
        board = h.snapshot()["best"][0]
        assert board["best"] == {"item": "shard 2", "value": 0.1, "ts": board["best"]["ts"], "pid": h.pid}
    finally:
        h.stop()
    with open(tmp_path / "run" / "status.json") as f:
        assert json.load(f)["best"][0]["best"]["value"] == 0.3     # flushed at stop


def test_best_api_noop_when_off():
    assert runmon.hub() is None
    assert runmon.best("delta", 1.0) is False


def _init(run_dir):
    runmon.init_worker(run_dir)


def _shard(i):
    with runmon.task(f"shard {i}", kind="shard"):
        for v in (-0.9, -0.5, -0.4 + 0.2 * i):
            runmon.best("delta", v, group="cmf A", item=f"shard {i}")
    return True


def test_best_from_real_workers(tmp_path):
    h = Hub(str(tmp_path / "run"), "t", _cfg()).start()
    try:
        with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=_init,
                                 initargs=(h.run_dir,)) as ex:
            assert all(ex.map(_shard, range(3)))

        def complete():
            g = (h.snapshot()["best"] or [{}])[0]
            return {it["item"]: it["value"] for it in g.get("items", [])} == \
                {"shard 0": -0.4, "shard 1": -0.4 + 0.2, "shard 2": -0.4 + 0.4}

        assert _wait(complete, 30)
        assert h.snapshot()["best"][0]["best"]["item"] == "shard 2"
    finally:
        h.stop()


def test_terminal_view_renders_best():
    from rich.console import Console
    from runmon.client.tui import render
    snap = {"run": {"id": "r"}, "tasks": [], "events": [], "best": BestBoard().snapshot()}
    b = BestBoard()
    b.add(_event(0.012, "shard 7"))
    b.add(_event(-0.3, "shard 1"))
    snap["best"] = b.snapshot()
    console = Console(width=120, record=True)
    console.print(render(snap))
    text = console.export_text()
    assert "Best values" in text and "+0.0120" in text and "from shard 7" in text and "1 above 0" in text
