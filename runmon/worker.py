"""
Progress nodes and pools of **worker processes**, shown by the main process's hub.

A worker (after :func:`runmon.init_worker`) has no hub, so its progress tree and
its pools live here, in a :class:`WorkerReporter`.  The reporter publishes them
as one small JSON **state file**, ``<run_dir>/workers/state.w<pid>.json``,
replaced atomically:

* every ``period`` seconds while the worker has running nodes or open pools
  (one daemon thread that only sleeps and writes — no computation);
* at once when a node opens or closes (at most every ``min_gap`` seconds), and
  always when the last running node closes — so a process that exits right
  after its work (``os._exit`` in a pool worker) leaves its final state behind.

The hub (:meth:`runmon.hub.Hub._tail_workers`) reads changed state files, puts
the worker's nodes into its own snapshot under the node they belong to (the
``parent`` id given to ``init_worker``, else the main process's deepest running
node when the worker first reports), lists the worker's pools with its own, and
marks the running nodes of a worker that died as ``lost``.

State, not events: an estimate updated thousands of times a second costs only
attribute assignments (see :mod:`runmon.progress`), and the event log does not
grow with progress updates.  Events (``stage_start`` ...) are unchanged.

State file::

    {"v": 1, "pid": 4243, "role": "worker", "ts": ..., "parent": 17,
     "last_progress": ..., "tasks": [<TaskNode.to_dict()> ...], "pools": [<monitor_info()> ...]}
"""

from __future__ import annotations

import itertools
import json
import os
import threading
import time
import weakref
from typing import Any, Callable, Dict, List, Optional

from runmon.progress import ProgressTree, TaskNode

STATE_SCHEMA = 1
STATE_GLOB = "state.w*.json"


def state_file(run_dir: str, pid: Optional[int] = None) -> str:
    """``<run_dir>/workers/state.w<pid>.json``."""
    return os.path.join(os.path.abspath(run_dir), "workers", f"state.w{pid or os.getpid()}.json")


def state_pid(path: str) -> Optional[int]:
    """Pid from ``state.w<pid>.json``."""
    name = os.path.basename(path)
    try:
        return int(name[len("state.w"):-len(".json")])
    except ValueError:
        return None


def pools_info(pools: Dict[int, "weakref.ref"]) -> List[Dict[str, Any]]:
    """``monitor_info()`` of every live pool in ``pools`` (dead references are dropped)."""
    out = []
    for handle, ref in list(pools.items()):
        pool = ref()
        if pool is None:
            pools.pop(handle, None)
            continue
        try:
            info = dict(pool.monitor_info())
        except Exception as e:
            info = {"name": repr(pool), "error": repr(e)}
        out.append(info)
    return out


class WorkerReporter:
    """A worker's progress tree + pools, published as its state file (see module docstring).

    :param run_dir: The run directory (as given to ``init_worker``).
    :param role: Role stamped on the state.
    :param parent: Id of the main process's node the worker's nodes belong under.
    :param period: Seconds between state writes while something runs.
    :param min_gap: Least seconds between writes caused by opening / closing nodes.
    """

    def __init__(self, run_dir: str, role: str = "worker", parent: Optional[int] = None,
                 period: float = 2.0, min_gap: float = 0.5):
        self.pid = os.getpid()
        self.path = state_file(run_dir)
        self.role = role
        self.parent = parent
        self.period = period
        self.min_gap = min_gap
        self.tree = ProgressTree(on_change=self._on_change)
        self._pools: Dict[int, "weakref.ref"] = {}
        self._pool_ids = itertools.count()
        #: ``hook(force)`` on every tick of the reporter thread (``force=False``) and
        #: before the final writes (``force=True``) — e.g. sending throttled reports.
        self.tick_hooks: List[Callable[[bool], None]] = []
        self._lock = threading.RLock()
        self._written = False            # a state file exists
        self._last_write = 0.0
        self._changes = 0                # structure changes (nodes / pools) so far
        self._saved = -1                 # value of _changes the file on disk reflects
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="runmon-worker", daemon=True)
        self._thread.start()

    # -- pools ----------------------------------------------------------------

    def register_pool(self, pool: Any) -> int:
        """Track a pool with ``monitor_info()`` (held weakly); returns its handle."""
        handle = next(self._pool_ids)
        self._pools[handle] = weakref.ref(pool)
        self._changes += 1
        self._wake.set()
        return handle

    def unregister_pool(self, handle: int) -> None:
        """Stop tracking a pool."""
        if self._pools.pop(handle, None) is not None:
            self._changes += 1
            self._wake.set()

    # -- state ----------------------------------------------------------------

    def _busy(self) -> bool:
        return bool(self._pools) or any(r.status == "running" for r in list(self.tree.roots))

    def state(self) -> Dict[str, Any]:
        """The JSON-ready state (what the hub reads)."""
        return {"v": STATE_SCHEMA, "pid": self.pid, "role": self.role, "ts": time.time(),
                "parent": self.parent, "last_progress": self.tree.last_progress,
                "tasks": self.tree.snapshot(), "pools": pools_info(self._pools)}

    def write(self) -> None:
        """Replace the state file now (never raises: monitoring must not stop the work)."""
        with self._lock:
            if not self._written and not self._busy() and not self.tree.roots:
                return                   # never reported anything: leave no file
            changes = self._changes      # read first: a change during the write is written next time
            try:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                tmp = f"{self.path}.tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(self.state(), f, default=str, separators=(",", ":"))
                os.replace(tmp, self.path)
                self._written = True
            except Exception:
                pass
            self._last_write = time.monotonic()
            self._saved = changes

    def _run_hooks(self, force: bool) -> None:
        for hook in list(self.tick_hooks):
            try:
                hook(force)
            except Exception:
                pass

    def _on_change(self, change: str, node: TaskNode) -> None:
        self._changes += 1
        if change == "close" and not self._busy():
            self._run_hooks(True)        # the worker may exit right after its work
            self.write()
        elif time.monotonic() - self._last_write >= self.min_gap:
            self.write()
        else:
            self._wake.set()

    def _loop(self) -> None:
        while True:
            self._wake.wait(self.period)
            self._wake.clear()
            self._run_hooks(False)
            if self._busy() or self._saved != self._changes:
                self.write()

    def close(self) -> None:
        """Send pending reports and write the final state (e.g. at worker exit)."""
        self._run_hooks(True)
        self.write()
