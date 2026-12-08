"""Guardrail G8 (#63): one event per guardrail trigger, so the rates can be counted and watched.

llm-guard reports what its guardrails did for one listing ({g1_removed, g2_flagged, g2_reasons,
fallback_reason}, see llm_guard/main.py). The gateway turns that report into events:

    G1  the cleaning removed something        "cleaned: email 1, html 2"
    G2  an injection was detected             "template note: rule:ignore_instructions_nl"
    G4  the LLM gave no valid note            "template note (NoteRejected)"
    G5  the note cited an alert not found     "template note (CitationError)"
    G6  the note used a forbidden phrase      "template note (WordingError)"
    G7  the LLM failed (timeout, HTTP error)  "template note (LLM error: TimeoutError)"
        or llm-guard itself did not answer    "no note: llm-guard unavailable"

An LLM that is switched off (fallback_reason "llm_off") is a setting, not a trigger.
Every event goes to the guardrail_events table (gateway/db.py) and to the log. Both keep the
listing ID only: the actions hold kinds, rule names and error class names, never listing text.
"""

import logging

log = logging.getLogger("gateway.guardrails")
if not log.handlers:  # uvicorn only sets up its own loggers: print ours to stdout (kubectl logs)
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)

CAUGHT_BY = {"NoteRejected": "G4", "CitationError": "G5", "WordingError": "G6"}
NOT_A_TRIGGER = {None, "injection", "llm_off"}  # injection is already the G2 event


def guardrail_events(guardrails: dict | None, note_source: str | None) -> list[dict]:
    """The events of one screening: [{"guardrail": "G2", "action": "..."}, ...]."""
    events = []
    if note_source == "unavailable":
        events.append({"guardrail": "G7", "action": "no note: llm-guard unavailable"})
    if not guardrails:
        return events
    removed = {kind: n for kind, n in (guardrails.get("g1_removed") or {}).items() if n}
    if removed:
        kinds = ", ".join(f"{kind} {n}" for kind, n in sorted(removed.items()))
        events.append({"guardrail": "G1", "action": f"cleaned: {kinds}"})
    if guardrails.get("g2_flagged"):
        reasons = ", ".join(guardrails.get("g2_reasons") or []) or "flagged"
        events.append({"guardrail": "G2", "action": f"template note: {reasons}"})
    reason = guardrails.get("fallback_reason")
    if reason not in NOT_A_TRIGGER:
        if reason in CAUGHT_BY:
            events.append({"guardrail": CAUGHT_BY[reason], "action": f"template note ({reason})"})
        else:
            events.append({"guardrail": "G7", "action": f"template note (LLM error: {reason})"})
    for event in events:  # the action strings are cut to the column size in the database
        event["action"] = event["action"][:200]
    return events


def log_events(listing_id: str, screening_id: str | None, events: list[dict]) -> None:
    """One log line per event, with the listing ID and never the listing text."""
    for event in events:
        log.info("guardrail %s listing_id=%s screening_id=%s: %s", event["guardrail"],
                 listing_id, screening_id, event["action"])
