# Model monitor

Finds out when a deployed ML model goes wrong: its inputs change, its confidence stops being
trustworthy, or its accuracy drops.

![Live demo: the texts get typos, a drift warning and an accuracy alert open, and both close after the texts are normal again](docs/demo.gif)

*Breaking the model on purpose, in real time: the texts get typos, and within a few seconds a drift
warning opens, then a critical accuracy alert. Real predictions of a compressed BERT model,
replayed at 40 per second with their true labels; the latencies are made up.*

```
your model's service ── SDK (background thread, batches) ──> FastAPI server ──> SQLite/Postgres
                                                               └─ alert checker ──> webhook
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
| `GET /drift` | PSI and KS test for every feature, the confidence and the predicted label; accuracy drop; for a period or the newest N predictions (`last`) |

Drift alarms account for sample size. With 100 predictions per window, the common "PSI > 0.1" rule
raised false alarms in 40% of simulated windows without drift; this rule did in 0.05%. The price:
at that size it finds only about half of the medium (0.5 sd) shifts; at 200 it finds 95%.

## Alerts
Create rules with `POST /rules`; a background thread checks them every `MONITOR_CHECK_SECONDS` and
sends messages to `MONITOR_WEBHOOK_URL` as JSON.

| Rule | Fires when | Default severity |
|---|---|---|
| `input_drift` | a feature, the confidence or the predicted label drifted | warning |
| `accuracy_drop` | accuracy is clearly below the reference | critical |
| `latency_p95` | p95 latency is above a limit | warning |
| `silence` | no predictions for too long | critical |

A problem opens one alert, however many checks it lasts. Reminders come at most once per cooldown,
and three healthy checks in a row close it. A failed webhook call is retried at the next check.
In the live demo (`python demo/alerts_demo.py`), a typo problem that fired in 22 checks led to 4
messages: a warning, a critical alert, and one "resolved" for each.

## Dashboard
React + TypeScript in `dashboard/`; needs Node.js. Build it once, and the server shows it at
`localhost:8100/dashboard/` (restart the server after the first build):
```powershell
cd dashboard; npm ci; npm run build
```
It refreshes every 10 seconds. The charts are plain SVG, without a chart library. Drift is measured
on the newest 200 predictions, like the alert rules by default, whatever period the charts show. If
`MONITOR_API_KEY` is set, the page asks for the key.

![Dashboard with one day of data](docs/dashboard.png)

Two demos (both need the built dashboard and the files from `experiments/collect.py`):
- `python demo/live_demo.py`: buttons that break the model, as in the recording above
- `python demo/dashboard_demo.py`: one day of data with typos in the last 3 hours, as in the picture

To change the page, run `npm run dev` next to the server on port 8100.

## Does it work? Problems caused on purpose
The compressed BERT sentiment model ran on normal and on changed inputs. In 200 simulated streams
per problem, the monitor checked the last 200 predictions after every 20 new ones. Delay = number
of predictions between the start of the problem and the first alarm.

| Problem | Model accuracy | Found without labels | Median delay | First signal to react | Found by accuracy (needs labels) |
|---|---|---|---|---|---|
| Typos in 30% of words | 95% → 85% | 100% | 80 | word pieces per word | 99%, delay 140 |
| Text cut to 3 words | 95% → 80% | 100% | 40 | number of words | 100%, delay 100 |
| Long reviews instead of sentences | 95% → 83% | 100% | 40 | number of words | 100%, delay 100 |
| Tweets instead of movie reviews | 95% → 85% | 100% | 60 | number of words, confidence, word pieces | 99.5%, delay 140 |
| 90% positive texts instead of 56% | 95% → 95% (harmless) | 100% | 100 | predicted label | 0.5% |
| Right answers changed, same texts | 95% → 77% | **not found** (5.5% = false-alarm level) | - | none | 100%, delay 80 |
| No problem | 95% | 5.5% false alarms (usual PSI > 0.1 rule: 63%) | - | - | 0% |

- **Most problems show up without any labels**, and earlier than in the accuracy.
- **When the meaning of the labels changes, only labels reveal it.** Input monitoring can't
  replace collecting some true answers.
- **Drift is not always damage:** the extra positive texts didn't hurt the model.

Limits: the problems are strong and start suddenly; the label changes and class mix are
simulated; labels are assumed to arrive at once. "No problem" counts any alarm in 20 checks of 5
signals. Reproduce with `experiments/collect.py`, then `experiments/drift_experiment.py`.

## Demo with a real model
Needs the sentiment API from [bert-compression](https://github.com/mrunmayp/bert-compression)
on port 8000. Create `demo/sst2.jsonl` with `demo/export_sst2.py`, then run `python demo/replay.py`.

## Tests
`python -m pytest` and `ruff check .`; in `dashboard/`: `npm test`
