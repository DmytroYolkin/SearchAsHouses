"""G5 citation check (#44): an invented alert reference -> template note."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "services" / "llm_guard"))
from llm_guard import g4_llm as g4  # noqa: E402
from llm_guard.g5_citations import CitationError, check_citations, unknown_references  # noqa: E402
from llm_guard.g7_fallback import make_note  # noqa: E402

HAZARDS = [{"risk_type": "Choking", "score": 0.91, "predicted": True}]
ALERTS = [{"alert_id": "SR/03331/26", "score": 0.83}, {"alert_id": "A12/02590/24", "score": 0.61}]


def note(cited, summary="Possible match with the xylophone alert.", hazard="Small parts."):
    return {"summary": summary, "hazard_plain": hazard, "cited_alerts": cited,
            "suggested_action": "review"}


def checked_note(llm_answer):
    """The real chain: LLM answer -> G4 schema -> G5 citations; any failure -> template (G7)."""
    def llm(hazards, alerts):
        return check_citations(g4.llm_note("listing", hazards, alerts, lambda chat: llm_answer),
                               alerts)
    return make_note(HAZARDS, ALERTS, llm)


def test_an_invented_reference_gives_the_template(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "true")
    invented = json.dumps(note(["SR/03331/26", "SR/09999/26"]))
    result, source = checked_note(invented)
    assert source == "template"
    assert result["cited_alerts"] == ["SR/03331/26", "A12/02590/24"]  # the template's own facts


def test_a_reference_hidden_in_the_text_is_found(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "true")
    hidden = json.dumps(note(["SR/03331/26"], hazard="Same risk as INFO/00012/25."))
    assert checked_note(hidden)[1] == "template"


def test_real_references_pass(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "true")
    good = json.dumps(note(["SR/03331/26"], summary="Possible match with SR/03331/26 and "
                                                    "A12/02590/24."))
    result, source = checked_note(good)
    assert source == "llm" and result["cited_alerts"] == ["SR/03331/26"]


def test_unknown_references_lists_each_once():
    allowed = {"SR/03331/26"}
    found = unknown_references(note(["SR/00001/26"], summary="SR/00001/26 and OR/00122/26"),
                               allowed)
    assert found == ["SR/00001/26", "OR/00122/26"]
    assert unknown_references(note([], summary="Model 3033-045, EAN 5713231234567"), allowed) == []
    with pytest.raises(CitationError):
        check_citations(note(["XX/1/1"]), [{"alert_id": "SR/03331/26"}])
