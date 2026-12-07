"""Guardrail G7 (#41): the template fallback note.

When the LLM is switched off (LLM_ENABLED=false), fails, times out, is blocked by the injection
detector (G2) or gives an answer that breaks the schema (G4), the citations (G5) or the wording
(G6), the officer still gets a note. It has the same four fields as the LLM note and is filled
only from facts the models produced: the predicted risk types and the candidate alerts with their
scores.
It never decides anything: suggested_action is always "review" ("possible match, needs review").
"""

import os

FIELDS = ("summary", "hazard_plain", "cited_alerts", "suggested_action")
MAX_CITED = 3  # the note names at most the three best candidate alerts


def llm_enabled() -> bool:
    """LLM_ENABLED=false (or 0/no/off) turns the LLM off: every note comes from the template."""
    return os.environ.get("LLM_ENABLED", "true").strip().lower() not in ("false", "0", "no", "off")


def fallback_note(hazards: list[dict], candidates: list[dict]) -> dict:
    """The template note.

    hazards:    [{"risk_type", "score", "predicted"}, ...] from the models service (/hazards)
    candidates: [{"alert_id", "score", ...}, ...] best first, from /candidates or the gateway
    """
    cited = candidates[:MAX_CITED]
    if cited:
        refs = ", ".join(f"{c['alert_id']} (similarity {c['score']:.2f})" for c in cited)
        summary = (f"Possible match with {len(cited)} Safety Gate alert(s): {refs}. "
                   "Needs review by a compliance officer.")
    else:
        summary = ("No close Safety Gate alert was found. A compliance officer can still review "
                   "the listing if there is another reason to doubt it.")
    predicted = [h for h in hazards if h.get("predicted")]
    if predicted:
        types = ", ".join(f"{h['risk_type']} ({h['score']:.2f})" for h in predicted)
        hazard_plain = f"The hazard model predicts these risk types: {types}."
    else:
        hazard_plain = "The hazard model predicts no risk type above its threshold."
    return {"summary": summary, "hazard_plain": hazard_plain,
            "cited_alerts": [c["alert_id"] for c in cited], "suggested_action": "review"}


def make_note(hazards: list[dict], candidates: list[dict], llm_note=None) -> tuple[dict, str]:
    """The note and where it came from ("llm" or "template").

    llm_note is a function that returns the LLM's note (#43) or raises on any failure; without
    it, with the LLM switched off, or when it fails, the template note is used.
    """
    if llm_note is None or not llm_enabled():
        return fallback_note(hazards, candidates), "template"
    try:
        return llm_note(hazards, candidates), "llm"
    except Exception:  # any LLM problem: the officer still gets a safe note
        return fallback_note(hazards, candidates), "template"
