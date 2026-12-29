"""Fill a monitor with one day of data in which the inputs go wrong, and keep it running.

Real predictions of the sentiment model (files from experiments/collect.py): normal texts, then
texts with typos in the last 3 hours. The times are made up, and so are the latencies.
Needs the built dashboard (npm run build in dashboard/). Stop it with Ctrl+C.
  python demo/dashboard_demo.py       then open http://127.0.0.1:8102/dashboard/
"""

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).parents[1]
URL = "http://127.0.0.1:8102"
WHO = {"model": "sentiment", "version": "demo"}
HOUR = 3600


def load(name: str) -> list[dict]:
    path = ROOT / "experiments" / "data" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def fill(api: httpx.Client) -> None:
    rng = random.Random(0)
    now = time.time()
    # Text i has the same number in both files, so no sentence appears twice
    normal, typos = load("normal")[:1700], load("typos")[1700:]
    times = [now - rng.uniform(3 * HOUR, 24 * HOUR) for _ in normal]
    times += [now - rng.uniform(0, 3 * HOUR) for _ in typos]
    predictions, labels = [], []
    for i, (row, ts) in enumerate(zip(normal + typos, times, strict=True)):
        event = {k: row[k] for k in ("label", "confidence", "features")}
        latency = rng.lognormvariate(2.0, 0.25)  # made up: median 7.4 ms
        predictions.append(WHO | event | {"id": f"demo-{i}", "ts": ts, "latency_ms": latency})
        labels.append({"prediction_id": f"demo-{i}", "label": row["true_label"], "ts": ts})
    for i in range(0, len(predictions), 1000):
        batch = {"predictions": predictions[i : i + 1000]}
        api.post("/ingest/predictions", json=batch).raise_for_status()
        api.post("/ingest/labels", json={"labels": labels[i : i + 1000]}).raise_for_status()
    healthy = {"start": now - 24 * HOUR, "end": now - 8 * HOUR}
    api.put("/reference", json=WHO | healthy).raise_for_status()
    for kind in ("input_drift", "accuracy_drop"):
        api.post("/rules", json=WHO | {"kind": kind}).raise_for_status()


def main(folder: str) -> None:
    settings = {
        "MONITOR_DATABASE_URL": f"sqlite:///{(Path(folder) / 'demo.db').as_posix()}",
        "MONITOR_CHECK_SECONDS": "2",
        "MONITOR_WEBHOOK_URL": "",
        "MONITOR_API_KEY": "",
    }
    command = [sys.executable, "-m", "uvicorn", "monitor_server.main:app", "--app-dir", "server",
               "--port", "8102", "--log-level", "warning"]  # fmt: skip
    server = subprocess.Popen(command, cwd=ROOT, env=os.environ | settings)
    try:
        with httpx.Client(base_url=URL, timeout=10) as api:
            for _ in range(100):
                try:
                    api.get("/health")
                    break
                except httpx.TransportError:
                    time.sleep(0.2)
            fill(api)
        print(f"Open {URL}/dashboard/ (Ctrl+C to stop)", flush=True)
        server.wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    # ignore_cleanup_errors: Windows may still hold the database file for a moment
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        main(folder)
