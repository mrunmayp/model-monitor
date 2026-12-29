"""Database reads shared by the API endpoints and the alert checker."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from monitor_server import metrics
from monitor_server.db import Label, Prediction

DRIFT_SAMPLE = 20_000  # rows per window; more adds time but almost no precision

DRIFT_COLUMNS = (
    Prediction.label,
    Prediction.confidence,
    Prediction.features,
    Label.label.label("true_label"),
)


def in_window(model: str, version: str, start: float, end: float):
    return (
        Prediction.model == model,
        Prediction.version == version,
        Prediction.ts >= start,
        Prediction.ts < end,
    )


def drift_sample(session: Session, model: str, version: str, start: float, end: float):
    """Up to DRIFT_SAMPLE rows. The SDK's ids are random, so the lowest ids are a random sample."""
    return session.execute(
        select(*DRIFT_COLUMNS)
        .outerjoin(Label, Label.prediction_id == Prediction.id)
        .where(*in_window(model, version, start, end))
        .order_by(Prediction.id)
        .limit(DRIFT_SAMPLE)
    ).all()


def newest(session: Session, model: str, version: str, count: int, labeled: bool = False):
    """The newest predictions; with labeled=True, the newest ones whose true label is known.
    So when labels come in late, accuracy is still judged on `count` predictions."""
    return session.execute(
        select(*DRIFT_COLUMNS, Prediction.latency_ms)
        .join(Label, Label.prediction_id == Prediction.id, isouter=not labeled)
        .where(Prediction.model == model, Prediction.version == version)
        .order_by(Prediction.ts.desc())
        .limit(count)
    ).all()


def drift_report(ref_rows, cur_rows) -> dict:
    """Compare two sets of predictions: every feature, confidence, label and accuracy."""
    names = sorted({name for row in [*ref_rows, *cur_rows] for name in row.features})
    # .get(): a feature missing from a prediction becomes None, which counts as its own bin
    return {
        "reference_predictions": len(ref_rows),
        "current_predictions": len(cur_rows),
        "confidence": metrics.compare(
            [r.confidence for r in ref_rows], [r.confidence for r in cur_rows]
        ),
        "label": metrics.compare([r.label for r in ref_rows], [r.label for r in cur_rows]),
        "accuracy": accuracy_report(ref_rows, cur_rows),
        "features": {
            name: metrics.compare(
                [r.features.get(name) for r in ref_rows], [r.features.get(name) for r in cur_rows]
            )
            for name in names
        },
    }


def accuracy_report(ref_rows, cur_rows) -> dict:
    return metrics.accuracy_drop([is_right(r) for r in ref_rows], [is_right(r) for r in cur_rows])


def is_right(row) -> bool | None:
    return None if row.true_label is None else row.label == row.true_label
