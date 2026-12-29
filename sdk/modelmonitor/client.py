"""Client library: the model's service calls this to report predictions.

    monitor = Monitor("http://localhost:8100", model="sentiment")
    pid = monitor.log_prediction("positive", confidence=0.97, features={"n_words": 12})
    monitor.log_label(pid, "negative")   # later, when the true answer is known
    monitor.close()                      # on shutdown: send what is still waiting

The rule behind the design: monitoring must never slow down or crash the service it watches.
So the log_* methods only put an event in a queue, and a background thread sends events in
batches. If the server is down for too long, events are dropped and counted, not kept forever.
"""

import atexit
import json
import logging
import math
import queue
import threading
import time
import urllib.error
import urllib.request
import uuid

log = logging.getLogger("modelmonitor")


class Monitor:
    def __init__(
        self,
        url: str,
        model: str,
        version: str = "1",
        api_key: str | None = None,
        batch_size: int = 100,  # the server accepts at most 1000
        flush_interval: float = 1.0,  # seconds an event may wait for its batch to fill
        max_queue: int = 10_000,
        max_retries: int = 3,
        timeout: float = 5.0,
    ):
        self.url, self.model, self.version, self.api_key = url.rstrip("/"), model, version, api_key
        self.batch_size, self.flush_interval = batch_size, flush_interval
        self.max_retries, self.timeout = max_retries, timeout
        self.sent = 0
        self.dropped = 0
        self._lock = threading.Lock()  # guards `dropped`, which several threads change
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        # daemon=True: this thread can't keep the program alive after the main code ends
        self._thread = threading.Thread(target=self._run, name="modelmonitor", daemon=True)
        self._thread.start()
        atexit.register(self.close)

    # ---------- Called by the service (fast, never raise) ----------

    def log_prediction(
        self,
        label: str,
        confidence: float,
        latency_ms: float | None = None,
        features: dict | None = None,
        prediction_id: str | None = None,
    ) -> str:
        """Queue one prediction. Returns its id; keep it if a true label may arrive later."""
        prediction_id = prediction_id or str(uuid.uuid4())
        try:
            event = {
                "id": prediction_id,
                "model": self.model,
                "version": self.version,
                "ts": time.time(),
                "label": str(label),
                "confidence": _number(confidence),
                "latency_ms": None if latency_ms is None else _number(latency_ms),
                "features": {str(k): _feature(v) for k, v in (features or {}).items()},
            }
            # One invalid event would make the server reject its whole batch, so check here.
            if not 0 <= event["confidence"] <= 1:
                raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
        except (TypeError, ValueError) as error:
            self._drop(1, f"invalid prediction: {error}")
        else:
            self._put(("predictions", event))
        return prediction_id

    def log_label(self, prediction_id: str, label: str) -> None:
        """Queue the true answer for an earlier prediction."""
        event = {"prediction_id": str(prediction_id), "label": str(label), "ts": time.time()}
        self._put(("labels", event))

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until every queued event was sent or dropped. False if time ran out."""
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.01)
        return True

    def close(self, timeout: float = 10.0) -> None:
        """Send what is waiting, then stop the thread. Safe to call twice."""
        self._stop.set()
        self._thread.join(timeout)
        atexit.unregister(self.close)

    # ---------- Background thread ----------

    def _put(self, item) -> None:
        if self._stop.is_set():
            self._drop(1, "monitor is closed")
            return
        try:
            self._queue.put_nowait(item)  # put() would block the service when the queue is full
        except queue.Full:
            self._drop(1, "queue is full")

    def _run(self) -> None:
        while not (self._stop.is_set() and self._queue.empty()):
            batch = self._next_batch()
            for kind in ("predictions", "labels"):
                events = [event for k, event in batch if k == kind]
                if events:
                    try:
                        self._send(kind, events)
                    except Exception as error:  # the thread must survive anything
                        self._drop(len(events), f"unexpected error: {error!r}")
            for _ in batch:
                self._queue.task_done()

    def _next_batch(self) -> list:
        """Collect events until the batch is full or flush_interval has passed."""
        batch = []
        deadline = time.monotonic() + self.flush_interval
        while len(batch) < self.batch_size:
            wait = deadline - time.monotonic()
            if wait <= 0:
                break
            try:
                # Wait in short slices so close() isn't stuck for a whole flush_interval
                batch.append(self._queue.get(timeout=min(wait, 0.1)))
            except queue.Empty:
                if self._stop.is_set():
                    break
        return batch

    def _send(self, kind: str, events: list[dict]) -> None:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        request = urllib.request.Request(
            f"{self.url}/ingest/{kind}", json.dumps({kind: events}).encode(), headers
        )
        reason = ""
        for attempt in range(self.max_retries + 1):
            if attempt:
                # Exponential backoff: 0.5 s, 1 s, 2 s. Cut short when the service is closing.
                self._stop.wait(0.5 * 2 ** (attempt - 1))
            try:
                with urllib.request.urlopen(request, timeout=self.timeout):
                    self.sent += len(events)
                    return
            except urllib.error.HTTPError as error:
                reason = f"server answered {error.code}"
                if error.code < 500 and error.code != 429:
                    break  # our request is wrong; sending it again gives the same answer
            except OSError as error:  # server unreachable, connection cut, timeout
                reason = str(error)
        self._drop(len(events), reason)

    def _drop(self, count: int, reason: str) -> None:
        with self._lock:
            self.dropped += count
        log.warning("dropped %d event(s): %s", count, reason)


def _number(value) -> float:
    value = float(value)  # also turns NumPy numbers into plain ones that JSON accepts
    if not math.isfinite(value):
        raise ValueError("NaN or infinite value")
    return value


def _feature(value) -> float | str:
    """Features are numbers or categories (text). True/False become categories."""
    return str(value) if isinstance(value, (str, bool)) else _number(value)
