"""Guardrail G5 (#44): the note may only cite alerts that the search really found.

An LLM can invent a plausible Safety Gate reference ("SR/01234/26") that does not exist or was not
retrieved. A wrong reference is worse than no note, because the officer would trust it. So:
1. every entry of cited_alerts must be one of the alert IDs that were sent to the LLM, and
2. summary and hazard_plain are scanned for anything that looks like an alert reference; each one
   must also be one of those IDs.
Any unknown reference -> the note is rejected and the template note (G7) is used.

Safety Gate IDs (12,135 alerts, #44): SR/03331/26, A12/02590/24 and 4-letter prefixes like
INFO/00012/25; all fit LETTERS(1-4) + optional 2 digits / 4-6 digits / 2 digits.
"""

import re

REFERENCE = re.compile(r"\b[A-Z]{1,4}\d{0,2}/\d{4,6}/\d{2}\b")


class CitationError(ValueError):
    """The note names an alert that was not retrieved (a ValueError, so G4's retry handles it)."""


def unknown_references(note: dict, allowed: set[str]) -> list[str]:
    """References in the note that are not in `allowed`, in order of appearance, no repeats."""
    found = list(note.get("cited_alerts") or [])
    for field in ("summary", "hazard_plain"):
        found += REFERENCE.findall(note.get(field) or "")
    return [ref for ref in dict.fromkeys(found) if ref not in allowed]


def check_citations(note: dict, alerts: list[dict]) -> dict:
    """The note unchanged if every reference is a retrieved alert; else CitationError."""
    unknown = unknown_references(note, {a["alert_id"] for a in alerts})
    if unknown:
        raise CitationError(f"unknown alert references: {unknown}")
    return note
