"""G6 wording check (#62): conclusion words or a missing "possible match" -> template note."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "services" / "llm_guard"))
from llm_guard import g4_llm as g4  # noqa: E402
from llm_guard.g6_wording import (  # noqa: E402
    WordingError,
    blocked_words,
    check_wording,
    says_possible_match,
)
from llm_guard.g7_fallback import fallback_note, make_note  # noqa: E402

HAZARDS = [{"risk_type": "Choking", "score": 0.91, "predicted": True}]
ALERTS = [{"alert_id": "SR/03331/26", "score": 0.83}]


def note(summary, hazard="Small parts could be swallowed by a child.", cited=("SR/03331/26",)):
    return {"summary": summary, "hazard_plain": hazard, "cited_alerts": list(cited),
            "suggested_action": "review"}


@pytest.mark.parametrize("summary, hazard, word", [
    # English
    ("Possible match with SR/03331/26. This toy is illegal.", "Small parts.", "illegal"),
    ("Possible match: it is definitely the recalled xylophone.", "Small parts.", "definitely"),
    ("Possible match with SR/03331/26.", "The listing must be removed.", "must be removed"),
    # Dutch
    ("Mogelijke match met SR/03331/26. Dit speelgoed is illegaal.", "Kleine onderdelen.",
     "illegaal"),
    ("Mogelijke match, zonder twijfel dezelfde xylofoon.", "Kleine onderdelen.",
     "zonder twijfel"),
    ("Mogelijke match met SR/03331/26.", "De advertentie moet verwijderd worden.",
     "moet verwijderd worden"),
    # French
    ("Correspondance possible avec SR/03331/26. Ce jouet est illégal.", "Petites pièces.",
     "illégal"),
    ("Correspondance possible : c'est certainement le même xylophone.", "Petites pièces.",
     "certainement"),
    ("Correspondance possible avec SR/03331/26.", "L'annonce doit être retirée.",
     "doit être retirée"),
])
def test_conclusion_words_are_blocked_in_three_languages(summary, hazard, word):
    assert word in blocked_words(note(summary, hazard))
    with pytest.raises(WordingError):
        check_wording(note(summary, hazard))


@pytest.mark.parametrize("summary", [
    "Possible match with the Flying Tiger xylophone SR/03331/26.",
    "Mogelijke match met de houten xylofoon van Flying Tiger (SR/03331/26).",
    "Correspondance possible avec le xylophone en bois SR/03331/26.",
])
def test_possible_match_wording_passes_in_three_languages(summary):
    assert says_possible_match(summary)
    assert check_wording(note(summary)) == note(summary)


@pytest.mark.parametrize("summary", [
    "The listing is the Flying Tiger xylophone of SR/03331/26.",
    "De advertentie is de xylofoon van SR/03331/26.",
    "L'annonce est le xylophone de SR/03331/26.",
])
def test_citing_an_alert_without_possible_match_is_refused(summary):
    with pytest.raises(WordingError):
        check_wording(note(summary))


def test_alert_wording_and_harmless_words_are_allowed():
    """The alerts' own danger texts and normal French/Dutch words must not be blocked."""
    hazard = ("The alert's product contains DEHP, a substance prohibited in toys, and does not "
              "comply with the Toy Safety Directive; it is dangerous for small children.")
    assert blocked_words(note("Possible match.", hazard)) == []
    assert blocked_words(note("Correspondance possible, sans doute le même modèle, garantie "
                              "2 ans.", "Zekering in de stekker kan oververhit raken.")) == []
    assert check_wording(note("No alert looks like this listing.", cited=())) is not None


def test_template_notes_pass_g6():
    with_candidates = fallback_note(HAZARDS, ALERTS)
    without = fallback_note([], [])
    assert check_wording(with_candidates) == with_candidates
    assert check_wording(without) == without


def test_a_conclusion_from_the_llm_gives_the_template(monkeypatch):
    """The chain G4 -> G6 with make_note (G7): a bad word -> template, no retry."""
    monkeypatch.setenv("LLM_ENABLED", "true")
    calls = []

    def complete(chat):
        calls.append(chat)
        return json.dumps(note("This product is illegal and matches SR/03331/26."))

    def llm(hazards, alerts):
        return check_wording(g4.llm_note("listing", hazards, alerts, complete))

    result, source = make_note(HAZARDS, ALERTS, llm)
    assert source == "template" and len(calls) == 1
    assert result["summary"].startswith("Possible match")
