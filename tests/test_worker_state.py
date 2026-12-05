"""Progress nodes and pools of worker processes reach the hub (RD-RunMon issue #6, pools table).

  - In a worker, ``task`` / ``open_task`` / ``current_task`` return real nodes; ``register_pool`` works.
  - A worker that reports nothing leaves no state file; closing its last node writes at once.
  - The hub shows worker nodes under the ``parent`` node (or its deepest running node), ids
    prefixed by the worker's pid; their pools appear with ``owner``.
  - A worker's progress counts against the stall alert.
  - A worker that exits mid-node: the node becomes ``lost`` and a ``worker_lost`` event is written;
    a worker that finished normally shows ``done``.
  - With real processes: three workers each open and advance a node, side by side.
  - Heartbeats leave worker nodes out (the event log does not grow with the workers).
"""

import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pytest

import runmon
from runmon.hub import Hub, HubConfig
from runmon.worker import WorkerReporter, state_file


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


def _walk(nodes):
    for n in nodes:
        yield n
        yield from _walk(n.get("children") or [])


class _FakePool:
    def __init__(self, name="eval"):
        self.name = name

    def monitor_info(self):
        return {"name": self.name, "workers": 2, "requested": 4, "pids": [], "completed": 7}


@pytest.fixture
def hub(tmp_path):
    h = Hub(str(tmp_path / "run"), "t", _cfg()).start()
    yield h
    h.stop()


# ---------------------------------------------------------------------------
# WorkerReporter on its own
# ---------------------------------------------------------------------------

def test_silent_worker_leaves_no_file(tmp_path):
    r = WorkerReporter(str(tmp_path), period=0.05)
    time.sleep(0.2)
    r.close()
    assert not os.path.exists(r.path)


def test_reporter_writes_on_close_and_periodically(tmp_path):
    r = WorkerReporter(str(tmp_path), parent=17, period=0.05, min_gap=10.0)
    node = r.tree.open("shard 1", kind="shard")
    node.estimate(0.25, T=0.5)
    assert _wait(lambda: os.path.exists(r.path) and json.load(open(r.path))["tasks"][0]["fraction"] == 0.25)
    st = json.load(open(r.path))
    assert st["parent"] == 17 and st["tasks"][0]["metrics"] == {"T": 0.5}
    node.close()                                   # last running node: written at once (despite min_gap)
    assert json.load(open(r.path))["tasks"][0]["status"] == "done"


def test_reporter_pools(tmp_path):
    r = WorkerReporter(str(tmp_path), period=0.05)
    pool = _FakePool()
    handle = r.register_pool(pool)
    assert _wait(lambda: os.path.exists(r.path) and json.load(open(r.path))["pools"])
    r.unregister_pool(handle)
    assert _wait(lambda: json.load(open(r.path))["pools"] == [])


# ---------------------------------------------------------------------------
# Hub merge (state files written by this test, pid = a live or a dead process)
# ---------------------------------------------------------------------------

def _write_state(run_dir, pid, tasks, pools=(), parent=None, last_progress=None):
    path = state_file(run_dir, pid)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"v": 1, "pid": pid, "role": "worker", "ts": time.time(), "parent": parent,
                   "last_progress": last_progress or time.time(), "tasks": tasks, "pools": list(pools)}, f)
    return path


def _node(id_, name, status="running", fraction=0.5, children=()):
    return {"id": id_, "name": name, "kind": "shard", "status": status, "fraction": fraction,
            "estimated": True, "metrics": {}, "children": list(children)}


def _live_pid():
    """A process that stays alive for the test (another pid than ours)."""
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    return p


def test_hub_puts_worker_nodes_under_parent_and_lists_pools(hub):
    with hub.tree.task("search", kind="stage") as stage:
        proc = _live_pid()
        try:
            _write_state(hub.run_dir, proc.pid, [_node(1, "shard 7 / pi")],
                         pools=[{"name": "eval", "workers": 3, "pids": []}], parent=stage.id)
            assert _wait(lambda: proc.pid in hub._wstates)
            snap = hub.snapshot()
            stage_d = snap["tasks"][0]
            child = stage_d["children"][-1]
            assert child["name"] == "shard 7 / pi" and child["id"] == f"w{proc.pid}:1" and child["pid"] == proc.pid
            pool = [p for p in snap["pools"] if p.get("owner_pid") == proc.pid][0]
            assert pool["name"] == "eval" and pool["owner"] == "shard 7 / pi"
            beat = hub.snapshot(workers=False)       # what heartbeats use
            assert all(not str(n["id"]).startswith("w") for n in _walk(beat["tasks"]))
        finally:
            proc.kill()
            proc.wait()


def test_default_anchor_is_deepest_running_node(hub):
    with hub.tree.task("search", kind="stage"), hub.tree.task("annealing") as method:
        proc = _live_pid()
        try:
            _write_state(hub.run_dir, proc.pid, [_node(1, "shard 1")])
            assert _wait(lambda: proc.pid in hub._wstates)
            assert hub._wanchor[proc.pid] == method.id
            names = [n["name"] for n in _walk(hub.snapshot()["tasks"][0]["children"][0]["children"])]
            assert names == ["shard 1"]
        finally:
            proc.kill()
            proc.wait()


def test_worker_progress_counts_for_stall(hub):
    hub.tree.last_progress = time.time() - 5000
    proc = _live_pid()
    try:
        _write_state(hub.run_dir, proc.pid, [_node(1, "shard 1")], last_progress=time.time())
        assert _wait(lambda: hub.tree.last_progress > time.time() - 60)
    finally:
        proc.kill()
        proc.wait()


def test_dead_worker_nodes_are_lost(hub):
    with hub.tree.task("search", kind="stage") as stage:
        proc = _live_pid()
        _write_state(hub.run_dir, proc.pid, [_node(1, "shard 3")], parent=stage.id)
        assert _wait(lambda: proc.pid in hub._wstates)
        proc.kill()
        proc.wait()
        assert _wait(lambda: proc.pid not in hub._wstates)
        node = [n for n in _walk(hub.snapshot()["tasks"]) if n["name"] == "shard 3"][0]
        assert node["status"] == "lost"
        assert any(e["kind"] == "worker_lost" and e["f"]["worker"] == proc.pid for e in hub.ring)
        assert not os.path.exists(state_file(hub.run_dir, proc.pid))


# ---------------------------------------------------------------------------
# Real worker processes
# ---------------------------------------------------------------------------

def _init(run_dir, parent):
    runmon.init_worker(run_dir, parent=parent)


def _shard_job(name, hold):
    pool = _FakePool(f"eval {name}")
    handle = runmon.register_pool(pool)
    with runmon.task(name, total=4, kind="shard") as node:
        assert runmon.current_task() is node
        for _ in range(2):
            node.advance()
        time.sleep(hold)
    runmon.unregister_pool(handle)
    return os.getpid()


def test_real_workers_side_by_side(hub):
    ctx = mp.get_context("spawn")
    with hub.tree.task("search", kind="stage") as stage:
        with ProcessPoolExecutor(3, mp_context=ctx, initializer=_init,
                                 initargs=(hub.run_dir, stage.id)) as ex:
            futs = [ex.submit(_shard_job, f"shard {i}", 3.0) for i in range(3)]

            def three_running():
                kids = hub.snapshot()["tasks"][0].get("children") or []
                return sum(1 for c in kids if c.get("status") == "running" and c.get("pid")) == 3

            assert _wait(three_running, 30)
            snap = hub.snapshot()
            kids = [c for c in snap["tasks"][0]["children"] if c.get("pid")]
            assert sorted(c["name"] for c in kids) == ["shard 0", "shard 1", "shard 2"]
            assert all(c["done"] == 2 and c["total"] == 4 for c in kids)
            assert sorted(p["name"] for p in snap["pools"] if p.get("owner_pid")) == \
                ["eval shard 0", "eval shard 1", "eval shard 2"]
            pids = {f.result() for f in futs}
        # the executor has shut its workers down: their nodes are kept as done, not lost
        assert _wait(lambda: not (pids & set(hub._wstates)), 30)
        done = [n for n in _walk(hub.snapshot()["tasks"]) if n.get("pid") in pids]
        assert done and all(n["status"] == "done" for n in done)
        assert not any(e["kind"] == "worker_lost" for e in hub.ring)
