"""Monitoring server: stores predictions and true labels, and computes metrics from them.

Run (from the project folder, venv active):
  uvicorn monitor_server.main:app --app-dir server --port 8100

Settings (environment variables):
  MONITOR_DATABASE_URL   default sqlite:///monitor.db
  MONITOR_API_KEY        if set, every request except /health needs it in the X-API-Key header
  MONITOR_CHECK_SECONDS  how often the alert rules are checked (default 60; 0 = never)
  MONITOR_WEBHOOK_URL    where alert messages are sent; without it they are only stored

Run one server process: each process checks the rules, so two would send every message twice.
"""

import math
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from monitor_server import alerts, metrics
from monitor_server.db import Alert, Label, Prediction, Reference, Rule, connect, insert_for
from monitor_server.queries import drift_report, drift_sample, in_window, newest

MAX_BATCH = 1000
MAX_WINDOWS = 1000
DAY = 86_400
DASHBOARD = Path(__file__).parents[2] / "dashboard" / "dist"  # made by `npm run build`


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = connect(os.environ.get("MONITOR_DATABASE_URL", "sqlite:///monitor.db"))
    interval = float(os.environ.get("MONITOR_CHECK_SECONDS", "60"))
    webhook = os.environ.get("MONITOR_WEBHOOK_URL")
    checker = alerts.Checker(app.state.engine, interval, webhook) if interval > 0 else None
    yield
    if checker:
        checker.stop()
    app.state.engine.dispose()


app = FastAPI(title="Model monitor", version="0.1", lifespan=lifespan)


def get_engine(request: Request) -> Engine:
    return request.app.state.engine


def check_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    expected = os.environ.get("MONITOR_API_KEY")
    # compare_digest takes equally long for any wrong key, so timing reveals nothing about it
    if expected and not secrets.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="missing or wrong X-API-Key header")


Db = Annotated[Engine, Depends(get_engine)]
protected = [Depends(check_api_key)]


# ---------- Request shapes ----------

Id = Annotated[str, Field(min_length=1, max_length=64)]
Name = Annotated[str, Field(min_length=1, max_length=100)]
Finite = Annotated[float, Field(allow_inf_nan=False)]


class PredictionIn(BaseModel):
    id: Id
    model: Name
    version: str = Field("1", min_length=1, max_length=50)
    ts: float = Field(gt=0, allow_inf_nan=False, description="Unix time in seconds")
    label: Name
    confidence: float = Field(ge=0, le=1)
    latency_ms: float | None = Field(None, ge=0, allow_inf_nan=False)
    features: dict[str, Finite | str] = Field(default_factory=dict, max_length=100)


class LabelIn(BaseModel):
    prediction_id: Id
    label: Name
    ts: float = Field(gt=0, allow_inf_nan=False)


class PredictionBatch(BaseModel):
    predictions: list[PredictionIn] = Field(min_length=1, max_length=MAX_BATCH)


class LabelBatch(BaseModel):
    labels: list[LabelIn] = Field(min_length=1, max_length=MAX_BATCH)


class ReferenceIn(BaseModel):
    model: Name
    version: str = Field("1", min_length=1, max_length=50)
    start: float = Field(ge=0, allow_inf_nan=False, description="Unix time, included")
    end: float = Field(gt=0, allow_inf_nan=False, description="Unix time, not included")


class RuleIn(BaseModel):
    model: Name
    version: str = Field("1", min_length=1, max_length=50)
    kind: Literal["input_drift", "accuracy_drop", "latency_p95", "silence"]
    severity: Literal["warning", "critical"] | None = Field(None, description="default: by kind")
    threshold: float | None = Field(
        None, gt=0, allow_inf_nan=False, description="latency_p95: ms; silence: seconds"
    )
    window: int = Field(200, ge=metrics.MIN_CURRENT, le=10_000, description="newest predictions")
    cooldown: float = Field(6 * 3600, ge=0, allow_inf_nan=False, description="seconds")

    @model_validator(mode="after")
    def check_threshold(self):
        needs_one = self.kind in alerts.NEEDS_THRESHOLD
        if needs_one != (self.threshold is not None):
            raise ValueError(f"{self.kind} {'needs a' if needs_one else 'takes no'} threshold")
        return self


# ---------- Endpoints: data in ----------


@app.get("/health")
def health(engine: Db):
    with engine.connect() as connection:
        connection.execute(select(1))
    return {"status": "ok"}


@app.post("/ingest/predictions", status_code=202, dependencies=protected)
def ingest_predictions(batch: PredictionBatch, engine: Db):
    """Store a batch. Sending the same batch twice is safe: known ids are skipped."""
    statement = insert_for(engine, Prediction).on_conflict_do_nothing(index_elements=["id"])
    with engine.begin() as connection:  # one transaction: all rows are stored, or none
        connection.execute(statement, [p.model_dump() for p in batch.predictions])
    return {"received": len(batch.predictions)}


@app.post("/ingest/labels", status_code=202, dependencies=protected)
def ingest_labels(batch: LabelBatch, engine: Db):
    """Store true labels. The most recent label for a prediction wins (people fix mistakes)."""
    statement = insert_for(engine, Label)
    statement = statement.on_conflict_do_update(
        index_elements=["prediction_id"],
        set_={"label": statement.excluded.label, "ts": statement.excluded.ts},
        where=Label.ts <= statement.excluded.ts,  # a late retry can't undo a newer correction
    )
    with engine.begin() as connection:
        connection.execute(statement, [item.model_dump() for item in batch.labels])
    return {"received": len(batch.labels)}


# ---------- Endpoints: data out ----------


@app.get("/models", dependencies=protected)
def list_models(engine: Db):
    """Every model version seen so far, with how much data it has."""
    query = (
        select(
            Prediction.model,
            Prediction.version,
            func.count().label("predictions"),
            func.count(Label.prediction_id).label("labeled"),
            func.min(Prediction.ts).label("first_ts"),
            func.max(Prediction.ts).label("last_ts"),
        )
        .outerjoin(Label, Label.prediction_id == Prediction.id)
        .group_by(Prediction.model, Prediction.version)
        .order_by(Prediction.model, Prediction.version)
    )
    with engine.connect() as connection:
        return [dict(row) for row in connection.execute(query).mappings()]


@app.get("/predictions", dependencies=protected)
def recent_predictions(model: str, engine: Db, limit: int = Query(50, ge=1, le=500)):
    """The newest predictions of one model, each with its true label if known."""
    query = (
        select(Prediction, Label.label.label("true_label"))
        .outerjoin(Label, Label.prediction_id == Prediction.id)
        .where(Prediction.model == model)
        .order_by(Prediction.ts.desc())
        .limit(limit)
    )
    with Session(engine) as session:
        return [as_dict(p) | {"true_label": true_label} for p, true_label in session.execute(query)]


def time_range(
    start: Annotated[float | None, Query(ge=0, allow_inf_nan=False)] = None,
    end: Annotated[float | None, Query(gt=0, allow_inf_nan=False)] = None,
) -> tuple[float, float]:
    """The ?start=&end= parameters (Unix seconds). Default: the last 24 hours."""
    end = time.time() if end is None else end
    start = max(0.0, end - DAY) if start is None else start
    if start >= end:
        raise HTTPException(status_code=422, detail="start must be before end")
    return start, end


TimeRange = Annotated[tuple[float, float], Depends(time_range)]


@app.get("/metrics", dependencies=protected)
def quality_metrics(
    model: str,
    version: str,
    period: TimeRange,
    engine: Db,
    window: float = Query(3600, gt=0, allow_inf_nan=False, description="window length in seconds"),
):
    """Volume, latency, accuracy and calibration: overall and per time window."""
    start, end = period
    count = math.ceil((end - start) / window)
    if count > MAX_WINDOWS:
        raise HTTPException(status_code=422, detail=f"{count} windows; maximum is {MAX_WINDOWS}")
    query = (
        select(
            Prediction.ts,
            Prediction.label,
            Prediction.confidence,
            Prediction.latency_ms,
            Label.label.label("true_label"),
        )
        .outerjoin(Label, Label.prediction_id == Prediction.id)
        .where(*in_window(model, version, start, end))
    )
    with engine.connect() as connection:
        rows = connection.execute(query).all()

    # Windows without predictions stay in the result: silence can mean an outage.
    groups = [[] for _ in range(count)]
    for row in rows:
        groups[min(int((row.ts - start) / window), count - 1)].append(row)
    return {
        "overall": summarize(rows),
        "windows": [{"start": start + i * window} | summarize(g) for i, g in enumerate(groups)],
    }


def summarize(rows) -> dict:
    return metrics.summarize(
        [r.label for r in rows],
        [r.confidence for r in rows],
        [r.latency_ms for r in rows],
        [r.true_label for r in rows],
    )


@app.put("/reference", dependencies=protected)
def set_reference(body: ReferenceIn, engine: Db):
    """Choose the healthy period that drift is measured against. Replaces an earlier choice."""
    inside = in_window(body.model, body.version, body.start, body.end)
    with Session(engine) as session, session.begin():
        count = session.scalar(select(func.count()).select_from(Prediction).where(*inside))
        if count < metrics.MIN_REFERENCE:
            detail = f"{count} predictions in this window; need at least {metrics.MIN_REFERENCE}"
            raise HTTPException(status_code=422, detail=detail)
        session.merge(
            Reference(model=body.model, version=body.version, start_ts=body.start, end_ts=body.end)
        )
    return body.model_dump() | {"predictions": count}


@app.get("/drift", dependencies=protected)
def drift(
    model: str,
    version: str,
    period: TimeRange,
    engine: Db,
    last: int | None = Query(
        None, ge=1, le=10_000, description="use the newest N predictions, whatever their time"
    ),
):
    """Compare a time window, or the newest predictions, with the reference: features,
    confidence, label and accuracy."""
    with Session(engine) as session:
        reference = session.get(Reference, (model, version))
        if reference is None:
            raise HTTPException(status_code=404, detail="no reference window; PUT /reference first")
        ref_rows = drift_sample(session, model, version, reference.start_ts, reference.end_ts)
        if last is None:
            cur_rows = drift_sample(session, model, version, *period)
        else:  # what the alert rules look at
            cur_rows = newest(session, model, version, last)
    return drift_report(ref_rows, cur_rows)


# ---------- Endpoints: alerts ----------


def as_dict(row) -> dict:
    return {column.key: getattr(row, column.key) for column in row.__table__.columns}


@app.post("/rules", status_code=201, dependencies=protected)
def create_rule(body: RuleIn, engine: Db):
    values = body.model_dump()
    values["severity"] = body.severity or alerts.DEFAULT_SEVERITY[body.kind]
    with Session(engine) as session, session.begin():
        rule = Rule(**values)
        session.add(rule)
        session.flush()  # sends the INSERT now, so the database fills in the id
        return as_dict(rule)


@app.get("/rules", dependencies=protected)
def list_rules(engine: Db):
    with Session(engine) as session:
        return [as_dict(rule) for rule in session.scalars(select(Rule).order_by(Rule.id))]


@app.delete("/rules/{rule_id}", status_code=204, dependencies=protected)
def delete_rule(rule_id: int, engine: Db):
    """Delete a rule and close its open alert. Past alerts stay."""
    with Session(engine) as session, session.begin():
        rule = session.get(Rule, rule_id)
        if rule is None:
            raise HTTPException(status_code=404, detail="no such rule")
        alert = alerts.open_alert(session, rule_id)
        if alert:
            alert.resolved_ts = time.time()
        session.delete(rule)


@app.get("/alerts", dependencies=protected)
def list_alerts(engine: Db, only_open: bool = False, limit: int = Query(50, ge=1, le=500)):
    """Alerts, newest first."""
    query = select(Alert).order_by(Alert.id.desc()).limit(limit)
    if only_open:
        query = query.where(Alert.resolved_ts.is_(None))
    with Session(engine) as session:
        return [as_dict(alert) for alert in session.scalars(query)]


# ---------- Dashboard ----------

# Same server for the page and the API, so the browser needs no cross-origin (CORS) permission.
# The page itself holds no data and needs no key; the endpoints it calls do.
if DASHBOARD.is_dir():
    app.mount("/dashboard", StaticFiles(directory=DASHBOARD, html=True), name="dashboard")
