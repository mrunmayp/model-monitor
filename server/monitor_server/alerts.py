"""Alerts: check the rules regularly, and tell someone once instead of at every check.

Kinds of rules:
  input_drift    a feature, the confidence or the predicted label differs from the reference
  accuracy_drop  the model is right less often than in the reference (needs true labels)
  latency_p95    the 95th percentile of latency is above `threshold` milliseconds
  silence        no prediction arrived for more than `threshold` seconds

The life of an alert: a rule fires -> the alert opens and a message is sent -> while it keeps
firing, a reminder at most every `cooldown` seconds -> RESOLVE_AFTER healthy checks in a row
close it. Without that last rule, a value hovering around its limit would open and close an
alert at every check.
"""

import json
import logging
import threading
import time
import urllib.request
from collections.abc import Callable

import numpy as np
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from monitor_server import metrics
from monitor_server.db import Alert, Prediction, Reference, Rule
from monitor_server.queries import accuracy_report, drift_report, drift_sample, newest

log = logging.getLogger("monitor_server.alerts")

RESOLVE_AFTER = 3
NEEDS_THRESHOLD = ("latency_p95", "silence")
# Changed inputs may be harmless (step 3: more positive texts); lost accuracy never is.
DEFAULT_SEVERITY = {
    "input_drift": "warning",
    "accuracy_drop": "critical",
    "latency_p95": "warning",
    "silence": "critical",
}
BAD = ("moderate", "major")


# ---------- Is there a problem right now? ----------


def evaluate(session: Session, rule: Rule, now: float) -> tuple[bool | None, str]:
    """(True = problem, False = healthy, None = can't tell; message)"""
    who = (rule.model, rule.version)
    if rule.kind == "silence":
        query = select(func.max(Prediction.ts))
        last = session.scalar(query.where(Prediction.model == who[0], Prediction.version == who[1]))
        if last is None:
            return None, ""
        quiet = now - last
        return quiet > rule.threshold, f"no predictions for {quiet:.0f} seconds"

    if rule.kind == "latency_p95":
        rows = newest(session, *who, rule.window)
        latencies = [r.latency_ms for r in rows if r.latency_ms is not None]
        if len(latencies) < metrics.MIN_CURRENT:
            return None, ""
        p95 = float(np.percentile(latencies, 95))
        return p95 > rule.threshold, f"p95 latency {p95:.1f} ms (limit {rule.threshold:g} ms)"

    reference = session.get(Reference, who)
    if reference is None:
        return None, ""
    ref_rows = drift_sample(session, *who, reference.start_ts, reference.end_ts)

    if rule.kind == "accuracy_drop":
        result = accuracy_report(ref_rows, newest(session, *who, rule.window, labeled=True))
        if result["level"] == "not_enough_data":
            return None, ""
        message = f"accuracy {result['reference']:.1%} -> {result['current']:.1%}"
        return result["level"] in BAD, message

    report = drift_report(ref_rows, newest(session, *who, rule.window))
    signals = {"confidence": report["confidence"], "label": report["label"]} | report["features"]
    if all(s["level"] == "not_enough_data" for s in signals.values()):
        return None, ""
    changed = [f"{name} (PSI {s['psi']:.2f})" for name, s in signals.items() if s["level"] in BAD]
    return bool(changed), "inputs changed: " + ", ".join(changed)


# ---------- Open, remind, resolve ----------


def open_alert(session: Session, rule_id: int) -> Alert | None:
    return session.scalar(
        select(Alert).where(Alert.rule_id == rule_id, Alert.resolved_ts.is_(None))
    )


def check_rule(engine: Engine, rule_id: int, now: float, send: Callable[[dict], None]) -> None:
    with Session(engine) as session, session.begin():
        rule = session.get(Rule, rule_id)
        if rule is None:  # deleted a moment ago
            return
        firing, message = evaluate(session, rule, now)
        alert = open_alert(session, rule_id)
        if firing is None or (not firing and alert is None):
            return  # can't tell: change nothing, and don't call an open alert solved

        event = None
        if firing:
            if alert is None:
                alert = Alert(
                    rule_id=rule.id, model=rule.model, version=rule.version, kind=rule.kind,
                    severity=rule.severity, opened_ts=now, firing_checks=0, notified=False,
                )  # fmt: skip
                session.add(alert)
            alert.message = message[:1000]
            alert.last_firing_ts = now
            alert.firing_checks += 1
            alert.healthy_checks = 0
            if rule.last_notified_ts is None or now - rule.last_notified_ts >= rule.cooldown:
                event = "firing"
        else:
            alert.healthy_checks += 1
            if alert.healthy_checks >= RESOLVE_AFTER:
                alert.resolved_ts = now
                event = "resolved" if alert.notified else None
        session.flush()
        alert_id, payload = alert.id, make_payload(alert, event)

    if event is None:
        return
    # The transaction is closed: a slow webhook must not keep the database locked.
    send(payload)
    if event == "firing":  # only reached if send() worked; if not, the next check tries again
        with Session(engine) as session, session.begin():
            rule, alert = session.get(Rule, rule_id), session.get(Alert, alert_id)
            alert.notified = True
            if rule:
                rule.last_notified_ts = now


def make_payload(alert: Alert, event: str | None) -> dict:
    status, message = alert.severity.upper(), alert.message
    if event == "resolved":
        minutes = (alert.resolved_ts - alert.opened_ts) / 60
        status, message = "RESOLVED", f"healthy again after {minutes:.1f} min (was: {message})"
    return {
        "text": f"[{status}] {alert.model} v{alert.version}, {alert.kind}: {message}",
        "event": event,
        "alert_id": alert.id,
        "severity": alert.severity,
        "kind": alert.kind,
        "model": alert.model,
        "version": alert.version,
        "opened_ts": alert.opened_ts,
    }


def check_all(engine: Engine, now: float, send: Callable[[dict], None]) -> None:
    with Session(engine) as session:
        rule_ids = session.scalars(select(Rule.id).order_by(Rule.id)).all()
    for rule_id in rule_ids:
        try:
            check_rule(engine, rule_id, now, send)
        except Exception:  # one broken rule or webhook must not stop the others
            log.exception("checking rule %d failed", rule_id)


# ---------- Background thread ----------


class Checker:
    """Runs check_all every `interval` seconds until stop()."""

    def __init__(self, engine: Engine, interval: float, webhook: str | None):
        self.engine, self.interval, self.webhook = engine, interval, webhook
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="alert-checker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):  # True as soon as stop() is called
            try:
                check_all(self.engine, time.time(), self.send)
            except Exception:  # e.g. the database is briefly unreachable
                log.exception("alert check failed")

    def send(self, payload: dict) -> None:
        log.warning(payload["text"])
        if self.webhook:
            headers = {"Content-Type": "application/json"}
            request = urllib.request.Request(self.webhook, json.dumps(payload).encode(), headers)
            with urllib.request.urlopen(request, timeout=5):
                pass

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
