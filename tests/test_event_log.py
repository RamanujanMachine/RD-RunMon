"""The event log reaches the viewers whole (RD-RunMon issue #3).

  - ``EventBuffer`` keeps each event once, oldest first, bounded.
  - A live source keeps events across snapshots (a snapshot carries only the last few).
  - A file source sees every event written after it opened, not only ``status.json``'s.
  - ``status.json`` carries ``HubConfig.status_events`` events.
  - ``/api/tail`` gives the end of the log; ``_lines_local(tail=n)`` reads only the end.
  - ``/api/stream`` sends each event once (``events_delta``), also bursts larger than a snapshot.
"""

import http.client
import json
import threading
import time

import pytest

from runmon import query as q
from runmon.client.sources import EventBuffer, FileSource, SocketSource
from runmon.events import make_event
from runmon.hub import Hub, HubConfig
from runmon.web.server import make_server


def _ev(i, pid=1):
    return {"pid": pid, "seq": i, "ts": 1000.0 + i, "kind": "k", "level": "INFO", "msg": f"e{i}"}


def _quiet_cfg(**kw):
    """A hub that cannot exceed its allocation or hit memory / disk thresholds on a test machine."""
    base = dict(sample_s=0.05, drain_s=0.02, status_s=0.05, heartbeat_s=3600, walltime_check_s=3600,
                cores=10**6, mem_low_frac=0.0, disk_low_mb=0.0)
    base.update(kw)
    return HubConfig(**base)


def _wait(cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_event_buffer_dedupes_and_bounds():
    b = EventBuffer(maxlen=5)
    assert [e["msg"] for e in b.add([_ev(1), _ev(2)])] == ["e1", "e2"]
    assert b.add([_ev(2), _ev(3)]) == [_ev(3)]                 # e2 already there
    assert b.add([_ev(3, pid=2)]) == [_ev(3, pid=2)]           # same seq, other process: a new event
    b.add([_ev(i) for i in range(4, 10)])
    assert len(b) == 5 and b.list()[-1]["msg"] == "e9"
    assert b.add([_ev(1)]) == [_ev(1)]                         # evicted keys are forgotten


def test_socket_source_keeps_events_across_snapshots():
    src = SocketSource("127.0.0.1", 1, "t", reconnect=False)
    for i in range(120):                                       # a burst between two snapshots
        src._on_message({"type": "event", "event": _ev(i)})
    src._on_message({"type": "snapshot", "ts": 1, "events": [_ev(i) for i in range(70, 120)]})
    src._on_message({"type": "event", "event": _ev(120)})
    msgs = [e["msg"] for e in src.snapshot()["events"]]
    assert msgs == [f"e{i}" for i in range(121)]               # nothing lost, nothing doubled


def test_file_source_tails_the_log(tmp_path):
    h = Hub(str(tmp_path / "run"), "t", _quiet_cfg(status_events=20)).start()
    try:
        assert _wait(lambda: (tmp_path / "run" / "status.json").exists())
        src = FileSource(h.run_dir)
        for i in range(300):                                   # far more than status.json carries
            h.event("burst", f"b{i}")
        h._drain()
        snap = src.snapshot()
        burst = [e["msg"] for e in snap["events"] if e["kind"] == "burst"]
        assert burst == [f"b{i}" for i in range(300)]
    finally:
        h.stop()


def test_status_file_carries_more_events(tmp_path):
    h = Hub(str(tmp_path / "run"), "t", _quiet_cfg(status_events=120)).start()
    try:
        for i in range(150):
            h.event("burst", f"b{i}")
        h.write_status()
        with open(tmp_path / "run" / "status.json") as f:
            assert len(json.load(f)["events"]) == 120
    finally:
        h.stop()


def test_lines_local_tail(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(_ev(i)) + "\n" for i in range(5000)))
    lines = list(q._lines_local(str(tmp_path), tail=10))
    assert [json.loads(x)["msg"] for x in lines] == [f"e{i}" for i in range(4990, 5000)]
    assert len(list(q._lines_local(str(tmp_path)))) == 5000


@pytest.fixture
def web(tmp_path):
    h = Hub(str(tmp_path / "run"), "web-test", _quiet_cfg()).start()
    for i in range(30):
        h.event("early", f"early {i}")
    h._drain()
    assert _wait(lambda: (tmp_path / "run" / "status.json").exists())
    httpd = make_server(FileSource(h.run_dir), lines=lambda tail=None: q._lines_local(h.run_dir, tail))
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
    yield httpd.server_address[1], h
    httpd.shutdown()
    httpd.server_close()
    h.stop()


def _get_json(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
    return json.loads(c.getresponse().read())


def test_api_tail(web):
    port, _ = web
    events = _get_json(port, "/api/tail?n=5")["events"]
    assert len(events) == 5 and events[-1]["msg"] == "early 29"
    assert len(_get_json(port, "/api/tail?n=oops")["events"]) > 5      # bad n: the default


def _sse_messages(resp, want, timeout=10.0):
    """Read ``snapshot`` SSE messages until ``want(messages)`` holds."""
    msgs, buf, end = [], b"", time.time() + timeout
    while time.time() < end and not want(msgs):
        line = resp.fp.readline()
        if line.startswith(b"data: "):
            msgs.append(json.loads(line[6:]))
    return msgs


def test_stream_sends_each_event_once(web):
    port, h = web
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/api/stream", headers={"Host": f"127.0.0.1:{port}"})
    resp = c.getresponse()
    first = _sse_messages(resp, lambda m: len(m) >= 1)[0]["snapshot"]
    assert first["events_delta"] is True
    for i in range(400):                                       # a burst far above a snapshot's 50
        h.event("burst", f"b{i}")
    h._drain()

    def got_all(msgs):
        return sum(1 for m in msgs for e in m["snapshot"]["events"] if e["kind"] == "burst") >= 400

    later = _sse_messages(resp, got_all)
    burst = [e["msg"] for m in later for e in m["snapshot"]["events"] if e["kind"] == "burst"]
    assert burst == [f"b{i}" for i in range(400)]
    seen = [(e["pid"], e["seq"]) for m in [{"snapshot": first}] + later for e in m["snapshot"]["events"]]
    assert len(seen) == len(set(seen))                         # no event sent twice
    c.close()
