# Model monitor

Finds out when a deployed ML model goes wrong: its inputs change, its confidence stops being
trustworthy, or its accuracy drops. Work in progress: drift experiments, alerts and a dashboard come next.

```
your model's service ── SDK (background thread, batches) ──> FastAPI server ──> SQLite/Postgres
```

## Quick start (PowerShell)
```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn monitor_server.main:app --app-dir server --port 8100   # then open localhost:8100/docs
```

## Report predictions
```python
from modelmonitor import Monitor

monitor = Monitor("http://127.0.0.1:8100", model="sentiment", version="1")
pid = monitor.log_prediction("positive", confidence=0.97, latency_ms=7.1, features={"n_words": 12})
monitor.log_label(pid, "negative")  # later, when the true answer is known
```

## Read the metrics
| Endpoint | Returns |
|---|---|
| `GET /metrics` | volume, latency p50/p95, accuracy with 95% interval, calibration error; per time window |
| `PUT /reference` | sets the healthy period that drift is measured against |
| `GET /drift` | PSI and KS test for every feature, the confidence and the predicted label |

Drift alarms account for sample size. With 100 predictions per window, the common "PSI > 0.1" rule
raised false alarms in 40% of simulated windows without drift; this rule did in 0.05%. The price:
at that size it finds only about half of the medium (0.5 sd) shifts; at 200 it finds 95%.

## Demo with a real model
Needs the sentiment API from [bert-compression](https://github.com/mrunmayp/bert-compression)
on port 8000. Create `demo/sst2.jsonl` with `demo/export_sst2.py`, then run `python demo/replay.py`.

## Tests
`python -m pytest` and `ruff check .`
