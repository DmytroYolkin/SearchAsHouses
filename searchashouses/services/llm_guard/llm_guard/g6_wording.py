"""Guardrail G6 (#62): the note says "possible match, needs review", never a conclusion.

SearchAsHouses only flags listings for a human officer. A note that says a product is "illegal" or
"definitely" the recalled one would read like a decision or a legal conclusion, which the system
must never give. So, on the free text of the note (summary and hazard_plain):
1. blocked words: legal conclusions ("illegal", "unlawful"), certainty ("definitely", "without
   doubt", "proven") and removal orders ("must be removed", "take down"), in English, Dutch and
   French (the note is in English since #43, but a model can slip into the listing's language);
2. required wording: when the note cites an alert, the summary must say "possible match" (or the
   Dutch / French version), so the officer reads it as a lead, not a verdict.
Any failure -> WordingError -> the template note (G7). No retry: like G5, a second LLM call would
cost time for a note that the template can replace.

Not blocked on purpose: "banned", "prohibited", "does not comply" and "dangerous". They appear in
the alerts' own danger texts ("a substance prohibited in toys"), which the note may explain.
"""

import re


class WordingError(ValueError):
    """The note uses a conclusion word or lacks the "possible match" wording."""


BLOCKED = {
    "en": ["illegal", "illegally", "unlawful", "against the law", "definitely", "certainly",
           "undoubtedly", "without (?:a |any )?doubt", "beyond doubt", "guaranteed", "proven",
           "must be removed", "should be removed", "remove the listing", "take down",
           "taken down"],
    "nl": ["illegaal", "onwettig", "onrechtmatig", "strafbaar", "absoluut", "zeker weten",
           "ongetwijfeld", "zonder (?:enige )?twijfel", "gegarandeerd", "bewezen",
           "moet verwijderd worden", "moet worden verwijderd", "verwijder de advertentie"],
    "fr": ["ill[ée]gale?s?", "illicites?", "d[ée]finitivement", "certainement",
           "sans aucun doute", "ind[ée]niablement", "prouv[ée]e?s?",
           "doit [êe]tre retir[ée]e?", "retirer l'annonce", "supprimer l'annonce"],
}
# "sans doute" alone means "probably" in French, so only "sans aucun doute" is blocked;
# "garanti(e)" is left out because "garantie" is also the warranty of a product.

POSSIBLE_MATCH = {
    "en": ["possible match(?:es)?", "possibly matches", "possible lookalike"],
    "nl": ["mogelijke? (?:match|overeenkomst)", "mogelijk overeenkomend"],
    "fr": ["correspondance possible", "possible correspondance", "correspondance potentielle"],
}

FIELDS = ("summary", "hazard_plain")


def _pattern(phrases: dict[str, list[str]]) -> re.Pattern:
    alternatives = "|".join(p for words in phrases.values() for p in words)
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)


BLOCKED_RE = _pattern(BLOCKED)
POSSIBLE_RE = _pattern(POSSIBLE_MATCH)


def blocked_words(note: dict) -> list[str]:
    """Blocked phrases found in the note's text fields, lower case, in order, no repeats."""
    found = [m.group(0).lower() for field in FIELDS
             for m in BLOCKED_RE.finditer(note.get(field) or "")]
    return list(dict.fromkeys(found))


def says_possible_match(text: str | None) -> bool:
    return bool(POSSIBLE_RE.search(text or ""))


def check_wording(note: dict) -> dict:
    """The note unchanged if its wording is safe; else WordingError (-> template note)."""
    words = blocked_words(note)
    if words:
        raise WordingError(f"conclusion words: {words}")
    if note.get("cited_alerts") and not says_possible_match(note.get("summary")):
        raise WordingError("the summary cites alerts without 'possible match' wording")
    return note
