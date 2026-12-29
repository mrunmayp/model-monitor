"""Watch an alert open and close, live. Starts its own monitor (port 8101) and webhook receiver.

Replays real predictions of the sentiment model: normal, then with typos, then normal again.
Needs the files from experiments/collect.py. Takes about half a minute.
  python demo/alerts_demo.py
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx

from modelmonitor import Monitor

ROOT = Path(__file__).parents[1]
URL, CHECK_SECONDS = "http://127.0.0.1:8101", 0.5
WHO = {"model": "sentiment", "version": "1"}
started = time.time()
messages = []


def say(text: str) -> None:
    print(f"{time.time() - started:5.1f} s  {text}", flush=True)


class Receiver(BaseHTTPRequestHandler):
    """Stands in for Slack or a similar service."""

    def do_POST(self):
        messages.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.end_headers()
        say(f"  MESSAGE  {messages[-1]['text']}")

    def log_message(self, *args):
        pass


def load(name: str) -> list[dict]:
    path = ROOT / "experiments" / "data" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def replay(monitor: Monitor, rows: list[dict], per_second: float | None = None) -> None:
    for row in rows:
        pid = monitor.log_prediction(row["label"], row["confidence"], features=row["features"])
        monitor.log_label(pid, row["true_label"])
        if per_second:
            time.sleep(1 / per_second)
    monitor.flush()


def main(folder: str) -> None:
    normal, typos = load("normal"), load("typos")
    webhook = HTTPServer(("127.0.0.1", 0), Receiver)
    threading.Thread(target=webhook.serve_forever, daemon=True).start()
    settings = {
        "MONITOR_DATABASE_URL": f"sqlite:///{(Path(folder) / 'demo.db').as_posix()}",
        "MONITOR_WEBHOOK_URL": f"http://127.0.0.1:{webhook.server_port}",
        "MONITOR_CHECK_SECONDS": str(CHECK_SECONDS),
        "MONITOR_API_KEY": "",
    }
    command = [sys.executable, "-m", "uvicorn", "monitor_server.main:app", "--app-dir", "server",
               "--port", "8101", "--log-level", "error"]  # fmt: skip
    log_file = open(Path(folder) / "server.log", "w")  # noqa: SIM115
    server = subprocess.Popen(
        command, cwd=ROOT, env=os.environ | settings, stdout=log_file, stderr=log_file
    )
    try:
        api = httpx.Client(base_url=URL, timeout=10)
        for _ in range(100):
            try:
                api.get("/health")
                break
            except httpx.TransportError:
                time.sleep(0.2)
        monitor = Monitor(URL, **WHO, flush_interval=0.1)
        begin = time.time()
        replay(monitor, normal[:1000])
        api.put("/reference", json=WHO | {"start": begin, "end": time.time()}).raise_for_status()
        for kind in ("input_drift", "accuracy_drop"):
            api.post("/rules", json=WHO | {"kind": kind}).raise_for_status()

        say("normal texts")
        replay(monitor, normal[1000:1200], per_second=60)
        say("typos start")
        replay(monitor, typos[1200:1600], per_second=60)
        say("typos end, normal texts again")
        replay(monitor, normal[1600:2000], per_second=60)
        time.sleep(4 * CHECK_SECONDS)
        monitor.close()

        for a in reversed(api.get("/alerts").json()):
            state = "resolved" if a["resolved_ts"] else "open"
            say(f"alert {a['id']}, {a['kind']}: fired in {a['firing_checks']} checks, now {state}")
        say(f"{len(messages)} messages sent in total")
    finally:
        server.terminate()
        server.wait(timeout=10)
        log_file.close()
        webhook.shutdown()


if __name__ == "__main__":
    # ignore_cleanup_errors: Windows may still hold the database file for a moment
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        main(folder)
