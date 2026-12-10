"""Tests for the note measurement tools of #183 (note_check.py, note_cases.py), no network."""

import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "services" / "llm_guard"))
import note_cases  # noqa: E402
import note_check  # noqa: E402
from llm_guard.main import ALERT_FIELDS  # noqa: E402

CASE = {"case": "BB-1001-test", "listing": "Houten xylofoon met kleine schroefjes.",
        "possible_match": True,
        "hazards": [{"risk_type": "Choking", "score": 0.91, "predicted": True}],
        "alerts": [{"alert_id": "SR/03331/26", "score": 0.7, "product": "Musical toy"}]}


def answer(summary):
    return lambda chat: json.dumps({"summary": summary, "hazard_plain": "Small screws.",
                                    "cited_alerts": ["SR/03331/26"],
                                    "suggested_action": "review"})


def test_a_possible_match_note_passes():
    good, reason, note = note_check.check(CASE, answer("Possible match: SR/03331/26."))
    assert good and reason == "ok" and note["cited_alerts"] == ["SR/03331/26"]


def test_a_matches_note_fails_on_g6():
    good, reason, note = note_check.check(CASE, answer("The listing matches SR/03331/26."))
    assert not good and reason.startswith("WordingError") and note is None


def too_many_requests():
    return urllib.error.HTTPError("https://example.invalid", 429, "Too Many Requests",
                                  {"Retry-After": "0"}, io.BytesIO())


def test_rate_limits_wait_and_try_again(monkeypatch):
    monkeypatch.setattr(note_check.time, "sleep", lambda seconds: None)
    replies = [too_many_requests(), too_many_requests(), "the answer"]

    def complete(chat):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert note_check.patient(complete)([]) == "the answer" and replies == []


def test_other_http_errors_are_not_retried(monkeypatch):
    calls = []

    def complete(chat):
        calls.append(chat)
        raise urllib.error.HTTPError("https://example.invalid", 401, "Unauthorized", {},
                                     io.BytesIO())

    with pytest.raises(urllib.error.HTTPError):
        note_check.patient(complete)([])
    assert len(calls) == 1


def test_the_dutch_sample_gets_its_own_case_name():
    names = [name for name, _ in note_cases.sample_listings()]
    assert len(names) == len(set(names)) and "NL-sample" in names


def test_a_case_holds_what_review_gets(monkeypatch):
    def fake_call(url, body=None):
        if url.endswith("/candidates"):
            return {"candidates": [{"alert_id": "SR/03331/26", "score": 0.70,
                                    "danger": "Small parts.", "url": "https://example.invalid"}]}
        return {"hazards": CASE["hazards"]}

    monkeypatch.setattr(note_cases, "call", fake_call)
    name, sample = note_cases.sample_listings()[0]
    case = note_cases.make_case(f"{name}-test", sample, "http://models", threshold=0.6)
    assert case["possible_match"] and case["top_score"] == 0.7
    assert case["alerts"] == [{"alert_id": "SR/03331/26", "score": 0.70,
                               "danger": "Small parts."}]  # url is not for the LLM


def test_the_stored_cases_only_hold_allowed_alert_fields():
    lines = (PROJECT / "data" / "samples" / "note_cases.jsonl").read_text(encoding="utf-8")
    cases = [json.loads(line) for line in lines.splitlines() if line.strip()]
    assert len(cases) == 14 and sum(c["possible_match"] for c in cases) == 12
    for case in cases:
        assert set(case) == {"case", "listing", "top_score", "possible_match", "hazards",
                             "alerts"}
        assert all(set(alert) <= set(ALERT_FIELDS) for alert in case["alerts"])
