"""The gateway's database layer (#55) on a temporary SQLite file."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("sqlalchemy")
PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "services" / "gateway"))
from gateway.db import Store, database_url, officer_decisions, screenings  # noqa: E402

ROW = {"listing_id": "BB-1001", "verdict": "possible_match", "top_score": 0.67,
       "verdict_threshold": 0.6324, "top_alerts": [{"alert_id": "SR/03331/26", "score": 0.67}],
       "hazards": [{"risk_type": "Choking", "score": 0.9}], "note_source": "llm",
       "bundle_version": "2", "git_commit": "d11c50e", "latency_ms": 120}


@pytest.fixture
def store(tmp_path):
    return Store(f"sqlite:///{tmp_path / 'test.db'}")


def test_a_screening_is_stored_and_read_back(store):
    screening_id = store.add_screening(ROW)
    saved = store.get_screening(screening_id)
    assert saved["listing_id"] == "BB-1001" and saved["top_alerts"][0]["alert_id"] == "SR/03331/26"
    assert saved["created_at"] is not None and store.count(screenings) == 1
    assert store.get_screening("no-such-id") is None


def test_no_listing_or_note_text_is_stored():
    names = {c.name for c in screenings.columns}
    assert not names & {"title", "description", "listing", "note", "text"}


def test_a_decision_needs_an_existing_screening(store):
    screening_id = store.add_screening(ROW)
    decision = {"decision": "confirmed_match", "matched_alert_id": "SR/03331/26",
                "risk_types": ["Choking"], "comment": None}
    assert store.add_decision(screening_id, decision) == 1
    assert store.add_decision("unknown", decision) is None
    assert store.count(officer_decisions) == 1


def test_the_database_url_comes_from_the_environment(monkeypatch):
    for key in ("DATABASE_URL", "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        monkeypatch.delenv(key, raising=False)
    assert database_url() is None  # no database configured: the gateway runs without one
    monkeypatch.setenv("POSTGRES_USER", "u")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p")
    monkeypatch.setenv("POSTGRES_DB", "d")
    assert database_url() == "postgresql+psycopg://u:p@postgres:5432/d"
