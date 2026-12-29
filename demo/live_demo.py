"""Break the model yourself and watch the monitor notice, live.

A stream of 40 predictions per second goes through the SDK into a monitor. Buttons on the
dashboard switch the texts from normal to typos, tweets and so on. The predictions are real
(files from experiments/collect.py, replayed in random order); the latencies are made up.
Needs the built dashboard (npm run build in dashboard/). Stop it with Ctrl+C.
  python demo/live_demo.py       then open http://127.0.0.1:8103/dashboard/?demo
"""

import json
import os
import random
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

import httpx
import uvicorn
from pydantic import BaseModel

from modelmonitor import Monitor

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "server"))
from monitor_server.main import app  # noqa: E402

PORT = 8103
URL = f"http://127.0.0.1:{PORT}"
WHO = {"model": "sentiment", "version": "live-demo"}
PER_SECOND = 40
Scenario = Literal["normal", "typos", "cut_off", "tweets", "long_reviews"]


def load(name: str) -> list[dict]:
    path = ROOT / "experiments" / "data" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---------- The buttons: two endpoints that exist only in this demo ----------


class Choice(BaseModel):
    scenario: Scenario


current = Choice(scenario="normal")


@app.get("/demo")
def get_scenario() -> Choice:
    return current


@app.post("/demo")
def set_scenario(choice: Choice) -> Choice:
    current.scenario = choice.scenario
    return current


# ---------- The stream ----------


def shuffled_forever(rows: list[dict], rng: random.Random):
    while True:
        yield from rng.sample(rows, len(rows))


def fill_history(api: httpx.Client, reference: list[dict], stream, latency) -> None:
    """A reference period, and three minutes of normal traffic so the charts aren't empty."""
    now = time.time()
    rows = [(now - 600 + i * 0.4, row) for i, row in enumerate(reference)]
    rows += [(now - 180 + i / PER_SECOND, next(stream)) for i in range(180 * PER_SECOND)]
    for start in range(0, len(rows), 1000):
        predictions, labels = [], []
        for i, (ts, row) in enumerate(rows[start : start + 1000], start):
            event = {k: row[k] for k in ("label", "confidence", "features")}
            predictions.append(WHO | event | {"id": f"past-{i}", "ts": ts, "latency_ms": latency()})
            labels.append({"prediction_id": f"past-{i}", "label": row["true_label"], "ts": ts})
        api.post("/ingest/predictions", json={"predictions": predictions}).raise_for_status()
        api.post("/ingest/labels", json={"labels": labels}).raise_for_status()
    period = {"start": now - 601, "end": now - 190}
    api.put("/reference", json=WHO | period).raise_for_status()
    for kind in ("input_drift", "accuracy_drop"):
        api.post("/rules", json=WHO | {"kind": kind}).raise_for_status()


def feed(server: uvicorn.Server) -> None:
    rng = random.Random()
    normal = load("normal")
    # The reference and the stream share no text; text i is the same one in all three files
    texts = {
        "normal": normal[1000:],
        "tweets": load("tweets"),
        "long_reviews": load("long_reviews"),
    }
    texts |= {name: load(name)[1000:] for name in ("typos", "cut_off")}
    streams = {name: shuffled_forever(rows, rng) for name, rows in texts.items()}

    def latency() -> float:
        return rng.lognormvariate(2.0, 0.25)  # made up: median 7.4 ms

    while not server.started:
        time.sleep(0.05)
    with httpx.Client(base_url=URL, timeout=30) as api:
        fill_history(api, normal[:1000], streams["normal"], latency)
    print(f"Open {URL}/dashboard/?demo (Ctrl+C to stop)", flush=True)

    monitor = Monitor(URL, **WHO, flush_interval=0.2)
    due = time.monotonic()
    while not server.should_exit:
        row = next(streams[current.scenario])
        pid = monitor.log_prediction(row["label"], row["confidence"], latency(), row["features"])
        monitor.log_label(pid, row["true_label"])
        due += 1 / PER_SECOND  # a fixed schedule: short delays don't add up
        time.sleep(max(0, due - time.monotonic()))


def main(folder: str) -> None:
    os.environ |= {
        "MONITOR_DATABASE_URL": f"sqlite:///{(Path(folder) / 'demo.db').as_posix()}",
        "MONITOR_CHECK_SECONDS": "1",
        "MONITOR_WEBHOOK_URL": "",
        "MONITOR_API_KEY": "",
    }
    server = uvicorn.Server(uvicorn.Config(app, port=PORT, log_level="error"))
    threading.Thread(target=feed, args=(server,), daemon=True).start()
    server.run()


if __name__ == "__main__":
    # ignore_cleanup_errors: Windows may still hold the database file for a moment
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        try:
            main(folder)
        except KeyboardInterrupt:
            pass
