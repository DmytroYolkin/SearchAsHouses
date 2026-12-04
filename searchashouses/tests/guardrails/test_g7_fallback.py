"""G7 template fallback note (#41). Standard library only."""

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "services" / "llm_guard"))
from llm_guard import g7_fallback as g7  # noqa: E402

HAZARDS = [{"risk_type": "Choking", "score": 0.91, "predicted": True},
           {"risk_type": "Fire", "score": 0.40, "predicted": False}]
CANDIDATES = [{"alert_id": "SR/03331/26", "score": 0.83},
              {"alert_id": "SR/02780/26", "score": 0.61},
              {"alert_id": "OR/00122/26", "score": 0.58},
              {"alert_id": "A12/00001/25", "score": 0.40}]
VERDICT_WORDS = ["illegal", "definitely", "certainly", "guaranteed", "must be removed", "banned"]


def llm_that_must_not_run(hazards, candidates):
    raise AssertionError("the LLM was called although LLM_ENABLED=false")


def test_llm_disabled_always_gives_the_template(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "false")
    note, source = g7.make_note(HAZARDS, CANDIDATES, llm_that_must_not_run)
    assert source == "template"
    assert set(note) == set(g7.FIELDS)  # the same four fields as the LLM note
    assert note["suggested_action"] == "review"  # always a human decision
    assert note["cited_alerts"] == ["SR/03331/26", "SR/02780/26", "OR/00122/26"]  # top 3
    text = (note["summary"] + " " + note["hazard_plain"]).lower()
    assert "possible match" in text and "needs review" in text
    assert "choking (0.91)" in text and "fire" not in text  # only predicted risk types
    assert not any(word in text for word in VERDICT_WORDS)


def test_a_failing_llm_falls_back(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "true")

    def broken(hazards, candidates):
        raise TimeoutError("no answer")

    assert g7.make_note(HAZARDS, CANDIDATES, broken)[1] == "template"
    assert g7.make_note(HAZARDS, CANDIDATES, lambda h, c: {"summary": "x"})[1] == "llm"


def test_no_candidates_and_no_hazards_still_give_a_safe_note(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "false")
    note, _ = g7.make_note([], [])
    assert note["cited_alerts"] == [] and note["suggested_action"] == "review"
    assert "no close safety gate alert" in note["summary"].lower()


def test_llm_enabled_values(monkeypatch):
    for value, expected in (("false", False), ("0", False), (" OFF ", False), ("true", True)):
        monkeypatch.setenv("LLM_ENABLED", value)
        assert g7.llm_enabled() is expected
    monkeypatch.delenv("LLM_ENABLED")
    assert g7.llm_enabled() is True  # default: on
