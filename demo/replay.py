"""Send real sentences to the sentiment API and report every prediction to the monitor.

This plays the role of a product that uses the model. Needs both servers running:
the sentiment API on port 8000 (model-compression project) and the monitor on port 8100.
  python demo/replay.py
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

from modelmonitor import Monitor

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--api", default="http://127.0.0.1:8000")
parser.add_argument("--monitor", default="http://127.0.0.1:8100")
parser.add_argument("--model", default="heads50_onnx_int8")
parser.add_argument("--limit", type=int, default=None, help="use only the first N sentences")
args = parser.parse_args()

lines = Path(__file__).with_name("sst2.jsonl").read_text(encoding="utf-8").splitlines()
rows = [json.loads(line) for line in lines][: args.limit]
monitor = Monitor(args.monitor, model="sentiment", version=args.model)
log_us, correct = [], 0

with httpx.Client(base_url=args.api, params={"model": args.model}, timeout=30) as api:
    for row in rows:
        response = api.post("/predict", json={"texts": [row["text"]]}).raise_for_status().json()
        p = response["predictions"][0]
        words = row["text"].split()

        start = time.perf_counter()
        prediction_id = monitor.log_prediction(
            p["label"],
            confidence=p["confidence"],
            latency_ms=response["inference_ms"],
            # Numbers that describe the input. The text itself stays private: it is never sent.
            features={
                "n_words": len(words),
                "avg_word_len": sum(map(len, words)) / len(words),
            },
        )
        log_us.append((time.perf_counter() - start) * 1e6)
        monitor.log_label(prediction_id, row["label"])
        correct += p["label"] == row["label"]

monitor.close()
print(f"{len(rows)} predictions, accuracy {correct / len(rows):.2%}")
print(f"log_prediction() took {statistics.median(log_us):.0f} microseconds (median)")
print(f"events sent: {monitor.sent}, dropped: {monitor.dropped}")
