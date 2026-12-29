"""Alert tests. They call check_all() with a made-up clock instead of waiting for real time."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from monitor_server import alerts
from monitor_server.main import app

WHO = {"model": "m", "version": "1"}


@pytest.fixture
def add(client):
    """Adds predictions, one per second from `start`. Default: 500 healthy ones as reference."""

    def add(start, count=200, words=lambda i: i % 50, right=True, latency=5.0, labeled=True):
        ids = [f"{start}-{i}" for i in range(count)]
        predictions = [
            WHO | {"id": id, "ts": start + i, "label": "a", "confidence": 0.9,
                   "latency_ms": latency, "features": {"n_words": words(i)}}
            for i, id in enumerate(ids)
        ]  # fmt: skip
        true = "a" if right else "b"
        labels = [{"prediction_id": id, "label": true, "ts": 1.0} for id in ids]
        assert client.post("/ingest/predictions", json={"predictions": predictions}).is_success
        if labeled:
            assert client.post("/ingest/labels", json={"labels": labels}).is_success

    add(1000, 500)
    client.put("/reference", json=WHO | {"start": 1000, "end": 1500}).raise_for_status()
    return add


@pytest.fixture
def check(client):
    """Runs all rules at a given time; returns the texts of the messages sent."""

    def check(now):
        sent = []
        alerts.check_all(app.state.engine, now, lambda payload: sent.append(payload["text"]))
        return sent

    return check


def rule(client, kind, **options):
    r = client.post("/rules", json=WHO | {"kind": kind} | options)
    assert r.status_code == 201, r.text
    return r.json()


def test_drift_is_a_warning_and_names_the_feature(client, add, check):
    rule(client, "input_drift")
    assert check(1) == []
    add(2000, words=lambda i: 100 + i)
    (text,) = check(2)
    assert text.startswith("[WARNING]")
    assert "n_words" in text and "confidence" not in text


def test_accuracy_drop_is_critical(client, add, check):
    rule(client, "accuracy_drop")
    add(2000, right=False)
    (text,) = check(1)
    assert text.startswith("[CRITICAL]") and "100.0% -> 0.0%" in text


def test_accuracy_uses_the_newest_labeled_predictions(client, add, check):
    rule(client, "accuracy_drop")
    add(2000, right=False)
    add(3000, labeled=False)  # newer, but the true labels aren't here yet
    assert len(check(1)) == 1


def test_latency(client, add, check):
    rule(client, "latency_p95", threshold=20)
    assert check(1) == []
    add(2000, latency=30)
    assert "30.0 ms" in check(2)[0]


def test_silence(client, add, check):
    rule(client, "silence", threshold=60)
    assert check(1550) == []  # the last prediction was at 1499
    assert len(check(1600)) == 1


def test_one_message_then_reminders_after_the_cooldown(client, add, check):
    rule(client, "accuracy_drop", cooldown=100)
    add(2000, right=False)
    messages = [len(check(now)) for now in (0, 10, 50, 99, 100, 150)]
    assert messages == [1, 0, 0, 0, 1, 0]
    (alert,) = client.get("/alerts").json()
    assert (alert["firing_checks"], alert["opened_ts"]) == (6, 0)


def test_resolves_after_three_healthy_checks_in_a_row(client, add, check):
    rule(client, "accuracy_drop")
    add(2000, right=False)
    check(1)
    add(3000)
    assert check(2) == check(3) == []
    assert len(client.get("/alerts?only_open=true").json()) == 1
    (text,) = check(4)
    assert text.startswith("[RESOLVED]") and "healthy again" in text
    assert client.get("/alerts?only_open=true").json() == []
    assert client.get("/alerts").json()[0]["resolved_ts"] == 4
    assert check(5) == []


def test_firing_again_restarts_the_healthy_count(client, add, check):
    rule(client, "accuracy_drop")
    add(2000, right=False)
    check(1)
    add(3000)
    check(2), check(3)
    add(4000, right=False)
    check(4)
    add(5000)
    assert check(5) == check(6) == []
    assert len(check(7)) == 1
    assert len(client.get("/alerts").json()) == 1


def test_new_problem_within_the_cooldown_sends_nothing(client, add, check):
    rule(client, "accuracy_drop", cooldown=1000)
    add(2000, right=False)
    check(1)
    add(3000)
    check(2), check(3), check(4)
    add(4000, right=False)
    assert check(5) == []
    assert len(client.get("/alerts").json()) == 2  # stored, though
    add(5000)
    assert check(6) == check(7) == check(8) == []  # no "resolved" for an unannounced alert


def test_failed_webhook_is_tried_again(client, add, check):
    rule(client, "accuracy_drop")
    add(2000, right=False)

    def broken(payload):
        raise OSError("webhook is down")

    alerts.check_all(app.state.engine, 1, broken)
    assert len(check(2)) == 1


def test_one_failing_rule_does_not_stop_the_next(client, add, check, monkeypatch):
    rule(client, "input_drift")
    rule(client, "accuracy_drop")
    add(2000, right=False)
    monkeypatch.setattr(alerts, "drift_report", lambda *rows: 1 / 0)
    assert len(check(1)) == 1


def test_no_reference_means_no_alert(client, check):
    rule(client, "input_drift")
    rule(client, "accuracy_drop")
    rule(client, "silence", threshold=1)
    assert check(1e9) == []


def test_deleting_a_rule_closes_its_alert(client, add, check):
    rule_id = rule(client, "accuracy_drop")["id"]
    add(2000, right=False)
    check(1)
    assert client.delete(f"/rules/{rule_id}").status_code == 204
    assert client.get("/rules").json() == []
    assert client.get("/alerts").json()[0]["resolved_ts"] is not None
    assert client.delete(f"/rules/{rule_id}").status_code == 404


@pytest.mark.parametrize("bad", [
    {"kind": "nope"}, {"kind": "silence"}, {"kind": "input_drift", "threshold": 1},
    {"kind": "input_drift", "window": 10}, {"kind": "input_drift", "severity": "meh"},
])  # fmt: skip
def test_invalid_rules(client, bad):
    assert client.post("/rules", json=WHO | bad).status_code == 422


def test_background_thread_calls_the_webhook(tmp_path, monkeypatch):
    received = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    webhook = HTTPServer(("127.0.0.1", 0), Receiver)
    threading.Thread(target=webhook.serve_forever, daemon=True).start()
    monkeypatch.setenv("MONITOR_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.delenv("MONITOR_API_KEY", raising=False)
    monkeypatch.setenv("MONITOR_CHECK_SECONDS", "0.05")
    monkeypatch.setenv("MONITOR_WEBHOOK_URL", f"http://127.0.0.1:{webhook.server_port}")
    with TestClient(app) as client:
        prediction = WHO | {"id": "p", "ts": 1.0, "label": "a", "confidence": 0.9}
        client.post("/ingest/predictions", json={"predictions": [prediction]})
        rule(client, "silence", threshold=60)
        deadline = time.monotonic() + 5
        while not received and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.2)  # several more checks: they must stay quiet
    webhook.shutdown()
    webhook.server_close()
    assert [(m["event"], m["severity"]) for m in received] == [("firing", "critical")]
