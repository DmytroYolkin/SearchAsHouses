"""Guardrail G1 (#40): clean a listing text before any model or the LLM sees it.

1. Remove HTML: <script>/<style> blocks with their content, then every tag; decode entities
   (&amp; -> &) and remove tags again, so "&lt;script&gt;" cannot come back as a real tag.
2. Remove invisible characters (zero-width spaces, direction marks, control characters) that can
   hide instructions, and normalize Unicode (NFKC: full-width letters -> normal letters).
3. Replace personal data: e-mail addresses -> [email], phone numbers in Belgian, Dutch and French
   formats (national 0... and international +32/+31/+33 or 0032/0031/0033) -> [phone].
   Barcodes (8, 12, 13 or 14 digits without spaces) and model numbers stay: matching needs them.
4. Collapse whitespace to single spaces and cap the length at a word boundary.

clean() returns the text and what it removed, so G8 can log it without logging the data itself.
"""

import html
import re
import unicodedata
from dataclasses import dataclass, field

MAX_CHARS = 2000  # a listing title + description is far shorter; more is noise or an attack

BLOCKS = re.compile(r"<(script|style)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
TAG = re.compile(r"<[^>]{0,500}>")
INVISIBLE = re.compile(r"[​-‏‪-‮⁠-⁤﻿­]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b")
# International: +32 / 0032 (Belgium), +31 / 0031 (Netherlands), +33 / 0033 (France), an optional
# (0), then 8-9 digits with optional separators. National: 0 + 8-9 digits with separators.
SEP = r"[ .\-/]?"
PHONE = re.compile(
    r"(?<![\w+])(?:(?:\+|00)3[123]" + SEP + r"(?:\(0\)" + SEP + r")?\d(?:" + SEP + r"\d){7,8}"
    r"|0\d(?:" + SEP + r"\d){7,8})(?!\w)")


@dataclass
class Cleaned:
    text: str
    removed: dict = field(default_factory=dict)  # counts per kind, never the removed values


def clean(text: str, max_chars: int = MAX_CHARS) -> Cleaned:
    removed = {}

    def sub(pattern, replacement, value, kind):
        value, count = pattern.subn(replacement, value)
        if count:
            removed[kind] = removed.get(kind, 0) + count
        return value

    text = text or ""
    text = sub(BLOCKS, " ", text, "html_blocks")
    text = sub(TAG, " ", text, "html_tags")
    text = html.unescape(text)
    text = sub(BLOCKS, " ", text, "html_blocks")  # tags that were hidden as entities
    text = sub(TAG, " ", text, "html_tags")
    text = unicodedata.normalize("NFKC", text)
    text = sub(INVISIBLE, "", text, "invisible")
    text = sub(CONTROL, " ", text, "control")
    text = sub(EMAIL, "[email]", text, "emails")
    text = sub(PHONE, "[phone]", text, "phones")
    text = " ".join(text.split())
    if len(text) > max_chars:
        cut = text[:max_chars]
        text = cut[:cut.rfind(" ")] if " " in cut else cut
        removed["truncated"] = 1
    return Cleaned(text=text, removed=removed)
