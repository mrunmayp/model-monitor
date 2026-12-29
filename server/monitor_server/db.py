"""Database tables and connection.

SQLite by default (one file, nothing to install). Set MONITOR_DATABASE_URL to use Postgres.
"""

from sqlalchemy import JSON, Engine, Float, Index, String, create_engine, event
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"
    # The SDK creates the id, so when it re-sends a batch the server can spot duplicates.
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model: Mapped[str] = mapped_column(String(100))
    version: Mapped[str] = mapped_column(String(50))
    ts: Mapped[float] = mapped_column(Float)  # Unix seconds (UTC): no time zone confusion
    label: Mapped[str] = mapped_column(String(100))
    confidence: Mapped[float] = mapped_column(Float)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    features: Mapped[dict] = mapped_column(JSON)
    # Every metric asks for "this model, in this time window"; the index makes that fast.
    __table_args__ = (Index("ix_predictions_model_ts", "model", "ts"),)


class Label(Base):
    """True answers. A separate table because they arrive later, or never.

    No foreign key: a label may reach the server before its prediction does (separate requests).
    """

    __tablename__ = "labels"
    prediction_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    label: Mapped[str] = mapped_column(String(100))
    ts: Mapped[float] = mapped_column(Float)


class Reference(Base):
    """The time window in which a model version was known to be healthy. Drift is measured
    against the predictions in it."""

    __tablename__ = "reference_windows"
    model: Mapped[str] = mapped_column(String(100), primary_key=True)
    version: Mapped[str] = mapped_column(String(50), primary_key=True)
    start_ts: Mapped[float] = mapped_column(Float)
    end_ts: Mapped[float] = mapped_column(Float)


class Rule(Base):
    """What to watch. alerts.py explains the kinds."""

    __tablename__ = "alert_rules"
    id: Mapped[int] = mapped_column(primary_key=True)
    model: Mapped[str] = mapped_column(String(100))
    version: Mapped[str] = mapped_column(String(50))
    kind: Mapped[str] = mapped_column(String(30))
    severity: Mapped[str] = mapped_column(String(10))
    threshold: Mapped[float | None] = mapped_column(Float)
    window: Mapped[int]  # how many of the newest predictions to look at
    cooldown: Mapped[float] = mapped_column(Float)  # seconds between two messages
    last_notified_ts: Mapped[float | None] = mapped_column(Float)


class Alert(Base):
    """One problem from start to end, however many checks it lasts."""

    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(primary_key=True)
    # No foreign key: the history stays when a rule is deleted
    rule_id: Mapped[int] = mapped_column(index=True)
    model: Mapped[str] = mapped_column(String(100))
    version: Mapped[str] = mapped_column(String(50))
    kind: Mapped[str] = mapped_column(String(30))
    severity: Mapped[str] = mapped_column(String(10))
    message: Mapped[str] = mapped_column(String(1000))
    opened_ts: Mapped[float] = mapped_column(Float)
    last_firing_ts: Mapped[float] = mapped_column(Float)
    resolved_ts: Mapped[float | None] = mapped_column(Float)
    firing_checks: Mapped[int]
    healthy_checks: Mapped[int]  # healthy checks in a row since it last fired
    notified: Mapped[bool]


def connect(url: str) -> Engine:
    engine = create_engine(url)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def set_pragmas(connection, _record):
            connection.execute("PRAGMA journal_mode=WAL")  # reads don't block writes
            connection.execute("PRAGMA busy_timeout=5000")  # wait for a lock instead of failing

    Base.metadata.create_all(engine)
    return engine


def insert_for(engine: Engine, table):
    """INSERT with ON CONFLICT support, which SQLAlchemy keeps in each database's own module."""
    dialect = {"sqlite": sqlite, "postgresql": postgresql}[engine.dialect.name]
    return dialect.insert(table)
