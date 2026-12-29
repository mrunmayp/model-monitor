"""SDK tests against a tiny real HTTP server, so the threads and network code really run."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from modelmonitor import Monitor


class FakeServer:
    """Records every request. `answers` holds the status codes to give first; then 202."""

    def __init__(self):
        self.requests, self.answers, self.headers = [], [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body))
                outer.headers.append(self.headers)
                self.send_response(outer.answers.pop(0) if outer.answers else 202)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)  # port 0 = any free port
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def events(self, kind):
        return [e for path, body in self.requests if path == f"/ingest/{kind}" for e in body[kind]]


@pytest.fixture
def server():
    s = FakeServer()
    yield s
    s.http.shutdown()
    s.http.server_close()


@pytest.fixture
def make_monitor():
    """Builds monitors and closes them after the test."""
    monitors = []

    def make(url, **options):
        monitors.append(Monitor(url, model="m", **({"flush_interval": 0.05} | options)))
        return monitors[-1]

    yield make
    for monitor in monitors:
        monitor.close()


def test_prediction_and_label_arrive(server, make_monitor):
    monitor = make_monitor(server.url, version="7", api_key="secret")
    pid = monitor.log_prediction("positive", 0.9, latency_ms=5, features={"n": 3, "ok": True})
    monitor.log_label(pid, "negative")
    assert monitor.flush()
    (p,), (label,) = server.events("predictions"), server.events("labels")
    assert (p["id"], p["model"], p["version"], p["confidence"]) == (pid, "m", "7", 0.9)
    assert p["features"] == {"n": 3, "ok": "True"}
    assert (label["prediction_id"], label["label"]) == (pid, "negative")
    assert server.headers[0]["X-API-Key"] == "secret"
    assert (monitor.sent, monitor.dropped) == (2, 0)


def test_events_are_sent_in_batches(server, make_monitor):
    monitor = make_monitor(server.url, batch_size=10, flush_interval=0.5)
    for _ in range(25):
        monitor.log_prediction("a", 0.5)
    assert monitor.flush()
    assert [len(body["predictions"]) for _, body in server.requests] == [10, 10, 5]


def test_retry_resends_the_same_ids(server, make_monitor):
    server.answers = [503]
    monitor = make_monitor(server.url)
    pid = monitor.log_prediction("a", 0.5)
    assert monitor.flush()
    assert [e["id"] for e in server.events("predictions")] == [pid, pid]
    assert (monitor.sent, monitor.dropped) == (1, 0)


def test_rejected_request_is_not_retried(server, make_monitor):
    server.answers = [422]
    monitor = make_monitor(server.url)
    monitor.log_prediction("a", 0.5)
    assert monitor.flush()
    assert len(server.requests) == 1
    assert monitor.dropped == 1


def test_dead_server_never_blocks_or_raises(make_monitor):
    monitor = make_monitor("http://127.0.0.1:9", max_queue=5, max_retries=0, timeout=0.2)
    start = time.perf_counter()
    for _ in range(1000):
        monitor.log_prediction("a", 0.5)
    assert time.perf_counter() - start < 1
    monitor.flush()
    assert (monitor.sent, monitor.dropped) == (0, 1000)


@pytest.mark.parametrize("confidence", [1.5, float("nan"), None, "high"])
def test_invalid_prediction_is_dropped_not_raised(server, make_monitor, confidence):
    monitor = make_monitor(server.url)
    monitor.log_prediction("a", confidence)
    monitor.log_prediction("a", 0.5)
    assert monitor.flush()
    assert (monitor.sent, monitor.dropped) == (1, 1)


def test_close_sends_what_is_waiting(server, make_monitor):
    monitor = make_monitor(server.url, flush_interval=30)
    monitor.log_prediction("a", 0.5)
    start = time.perf_counter()
    monitor.close()
    assert time.perf_counter() - start < 2
    assert len(server.events("predictions")) == 1
    monitor.log_prediction("a", 0.5)  # after close: dropped, no error
    assert monitor.dropped == 1
