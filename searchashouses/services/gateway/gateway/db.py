"""The gateway's database (#55, #56, #63): screenings, officer decisions, guardrail events.

SQLAlchemy Core, so the same code runs on Postgres in the cluster and on a temporary SQLite
file in the tests. No personal data: a screening stores the listing id, the verdict, the alert
references with their scores, the risk types and the versions, never the listing text or the
note text (they can contain what G1 removes).

Connection (env): DATABASE_URL, or POSTGRES_USER + POSTGRES_PASSWORD + POSTGRES_DB (+ POSTGRES_HOST,
default "postgres"). Without them the gateway runs without a database (screening_id = null).
"""

import os
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    insert,
    select,
)

metadata = MetaData()

screenings = Table(
    "screenings", metadata,
    Column("id", String(36), primary_key=True),  # a UUID, returned as screening_id
    Column("listing_id", String(100), nullable=False, index=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("verdict", String(20), nullable=False),
    Column("top_score", Float),
    Column("verdict_threshold", Float),
    Column("top_alerts", JSON),  # [{"alert_id", "score"}, ...] best first
    Column("hazards", JSON),  # [{"risk_type", "score"}, ...] predicted only
    Column("note_source", String(20)),
    Column("bundle_version", String(20)),
    Column("git_commit", String(40)),
    Column("latency_ms", Integer),
)

officer_decisions = Table(
    "officer_decisions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("screening_id", String(36), ForeignKey("screenings.id"), nullable=False, index=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("decision", String(30), nullable=False),  # see gateway.main.FeedbackIn
    Column("matched_alert_id", String(30)),  # the alert the officer confirms, if any
    Column("risk_types", JSON),  # the risk types the officer confirms
    Column("comment", Text),  # free text; officers are asked not to write personal data
)


guardrail_events = Table(  # G8 (#63): one row per guardrail trigger, see gateway/g8_events.py
    "guardrail_events", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("screening_id", String(36), ForeignKey("screenings.id"), index=True),
    Column("listing_id", String(100), nullable=False, index=True),
    Column("guardrail", String(4), nullable=False, index=True),  # G1 ... G7
    Column("action", String(200), nullable=False),  # what was done; never listing text
)


def database_url() -> str | None:
    """DATABASE_URL, else a Postgres URL from the POSTGRES_* variables, else None."""
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    user, password, name = (os.environ.get(k) for k in
                            ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"))
    if not (user and password and name):
        return None
    host = os.environ.get("POSTGRES_HOST", "postgres")
    return f"postgresql+psycopg://{user}:{password}@{host}:5432/{name}"


class Store:
    """Writes and reads screenings and decisions; creates the tables if they do not exist."""

    def __init__(self, url: str):
        self.engine = create_engine(url, pool_pre_ping=True)
        metadata.create_all(self.engine)

    def add_screening(self, row: dict) -> str:
        screening_id = str(uuid.uuid4())
        with self.engine.begin() as conn:
            conn.execute(insert(screenings).values(
                id=screening_id, created_at=datetime.now(timezone.utc), **row))
        return screening_id

    def get_screening(self, screening_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(screenings).where(screenings.c.id == screening_id)).first()
        return dict(row._mapping) if row else None

    def add_decision(self, screening_id: str, decision: dict) -> int | None:
        """The new decision's id, or None when the screening does not exist."""
        if self.get_screening(screening_id) is None:
            return None
        with self.engine.begin() as conn:
            result = conn.execute(insert(officer_decisions).values(
                screening_id=screening_id, created_at=datetime.now(timezone.utc), **decision))
        return result.inserted_primary_key[0]

    def add_events(self, screening_id: str | None, listing_id: str, events: list[dict]) -> None:
        """One guardrail_events row per event (G8)."""
        if not events:
            return
        now = datetime.now(timezone.utc)
        with self.engine.begin() as conn:
            conn.execute(insert(guardrail_events), [
                {"created_at": now, "screening_id": screening_id, "listing_id": listing_id,
                 **event} for event in events])

    def guardrail_counts(self) -> dict[str, int]:
        """Number of events per guardrail, e.g. {"G1": 12, "G2": 3}."""
        query = (select(guardrail_events.c.guardrail, func.count())
                 .group_by(guardrail_events.c.guardrail).order_by(guardrail_events.c.guardrail))
        with self.engine.connect() as conn:
            return {guardrail: count for guardrail, count in conn.execute(query)}

    def count(self, table: Table) -> int:
        with self.engine.connect() as conn:
            return len(conn.execute(select(table.c.id)).all())


def store_from_env() -> Store | None:
    url = database_url()
    return Store(url) if url else None
