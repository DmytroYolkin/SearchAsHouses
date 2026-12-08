"""Unit tests for ingest/export_feedback.py (#67): only allowed fields leave the cluster."""

import json
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "ingest"))
import export_feedback as ef  # noqa: E402

ROW = {"decision_id": 7, "decided_at": "2026-12-08T19:24:00+00:00", "decision": "not_a_match",
       "matched_alert_id": None, "risk_types": [], "has_comment": True,
       "screening_id": "s-1", "listing_id": "BB-1005", "screened_at": "2026-12-08T19:23:00+00:00",
       "verdict": "possible_match", "top_score": 0.667, "verdict_threshold": 0.531,
       "top_alerts": [{"alert_id": "SR/02332/26", "score": 0.667}], "bundle_version": "4",
       "git_commit": "40be237", "comment": "Seller Jan Peeters, call 0470 12 34 56"}


def test_records_keep_only_the_allowed_fields():
    records = ef.to_records([json.dumps(ROW), ""])
    assert len(records) == 1
    assert "comment" not in records[0] and records[0]["has_comment"] is True
    assert set(records[0]) == set(ef.FIELDS)
    assert "Peeters" not in json.dumps(records)  # the officer's free text never leaves


def test_an_unknown_decision_stops_the_export():
    with pytest.raises(ValueError):
        ef.to_records([json.dumps({**ROW, "decision": "remove_listing"})])


def test_summary_counts_the_decisions():
    rows = [json.dumps({**ROW, "decision_id": i, "decision": d, "screening_id": f"s-{i}"})
            for i, d in enumerate(["confirmed_match", "confirmed_match", "needs_more_info"], 1)]
    info = ef.summary(ef.to_records(rows))
    assert info == {"decisions": 3, "confirmed_match": 2, "not_a_match": 0, "needs_more_info": 1,
                    "screenings": 3, "last_decision_id": 3, "bundle_versions": ["4"]}
