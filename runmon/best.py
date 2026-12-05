"""
Best values found so far — e.g. the best δ of each shard of each CMF.

A program reports a candidate with :func:`runmon.best`::

    runmon.best("delta", d, group="pFq(3,2)", item="shard 7")     # any process

Only improvements count (``mode="max"``: larger is better, ``"min"``: smaller).
They travel as ``best`` events (level ``DEBUG``), so they work from worker
processes too and the log keeps the history.  Each process throttles them with a
:class:`BestTracker`: per ``(name, group, item)`` at most one event every
``min_gap`` seconds, always carrying the latest best (a pending improvement is
sent by the next tick of the hub / the worker's reporter thread, or at exit).

The hub keeps a :class:`BestBoard` built from those events — the best per item
and per group — and puts it in every snapshot as ``best``::

    [{"name": "delta", "group": "pFq(3,2)", "mode": "max",
      "best": {"item": "shard 7", "value": 0.012, "ts": ...},
      "items": [{"item": "shard 1", "value": -0.41, "ts": ...}, ...]}, ...]

``items`` keep the order in which the items were first reported.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from runmon.events import make_event

Key = Tuple[str, str, str]


def _better(new: float, old: Optional[float], mode: str) -> bool:
    if old is None:
        return True
    return new < old if mode == "min" else new > old


class BestTracker:
    """Per-process filter of :func:`runmon.best` reports (improvements, throttled).

    :param emit: Receives each ``best`` event (the hub's ``publish`` / the worker's file).
    :param min_gap: Least seconds between two events of one key.
    """

    def __init__(self, emit: Callable[[Dict[str, Any]], None], min_gap: float = 5.0):
        self.emit = emit
        self.min_gap = min_gap
        self._best: Dict[Key, float] = {}
        self._sent_at: Dict[Key, float] = {}
        self._pending: Dict[Key, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def update(self, name: str, value: Any, group: Any = None, item: Any = None,
               mode: str = "max", **fields: Any) -> bool:
        """Report a candidate; ``True`` if it improved its item's best (cheap otherwise)."""
        try:
            v = float(value)
        except (TypeError, ValueError):
            return False
        if math.isnan(v):
            return False
        key = (str(name), "" if group is None else str(group), "" if item is None else str(item))
        with self._lock:
            if not _better(v, self._best.get(key), mode):
                return False
            self._best[key] = v
            ev = make_event("best", f"best {key[0]} {v:.6g}" + (f" · {key[1]}" if key[1] else "")
                            + (f" · {key[2]}" if key[2] else ""), "DEBUG",
                            name=key[0], group=key[1], item=key[2], value=v, mode=mode, **fields)
            now = time.monotonic()
            if now - self._sent_at.get(key, -math.inf) >= self.min_gap:
                self._sent_at[key] = now
                self._pending.pop(key, None)
            else:
                self._pending[key] = ev
                return True
        self._emit(ev)
        return True

    def flush(self, force: bool = False) -> None:
        """Send pending improvements whose gap has passed (all with ``force``)."""
        now = time.monotonic()
        out = []
        with self._lock:
            for key, ev in list(self._pending.items()):
                if force or now - self._sent_at.get(key, -math.inf) >= self.min_gap:
                    out.append(ev)
                    self._sent_at[key] = now
                    del self._pending[key]
        for ev in out:
            self._emit(ev)

    def _emit(self, ev: Dict[str, Any]) -> None:
        try:
            self.emit(ev)
        except Exception:                # monitoring must never break the program
            pass


class BestBoard:
    """The run's best values, from ``best`` events (hub side)."""

    def __init__(self) -> None:
        self._groups: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def add(self, ev: Dict[str, Any]) -> None:
        """Account one ``best`` event (worse values than known are ignored)."""
        f = ev.get("f") or {}
        try:
            v = float(f.get("value"))
        except (TypeError, ValueError):
            return
        mode = f.get("mode") or "max"
        gkey = (str(f.get("name") or ""), str(f.get("group") or ""))
        g = self._groups.get(gkey)
        if g is None:
            g = self._groups[gkey] = {"name": gkey[0], "group": gkey[1], "mode": mode, "items": {}}
        item = str(f.get("item") or "")
        cur = g["items"].get(item)
        if cur is None or _better(v, cur["value"], mode):
            g["items"][item] = {"item": item, "value": v, "ts": ev.get("ts"), "pid": ev.get("pid")}

    def snapshot(self) -> List[Dict[str, Any]]:
        """JSON-ready board (see module docstring)."""
        out = []
        for g in list(self._groups.values()):
            items = list(g["items"].values())
            if not items:
                continue
            pick = min if g["mode"] == "min" else max
            best = pick(items, key=lambda it: it["value"])
            out.append({"name": g["name"], "group": g["group"], "mode": g["mode"],
                        "best": dict(best), "items": [dict(it) for it in items]})
        return out
