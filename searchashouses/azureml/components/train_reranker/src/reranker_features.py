"""Exact-match features for the re-ranker (#69).

The matcher (bi-encoder) finds alerts that *mean* the same as a listing; it is weak at exact
codes: two kettles of one brand with other model numbers look almost the same to it. These
features say whether the listing shares a code with one candidate alert:
- barcode: an 8, 12, 13 or 14 digit number in the listing is one of the alert's barcodes
- brand: the alert's brand appears as whole words in the listing
- model: one of the alert's model numbers (>= 4 letters/digits with a digit) appears in the
  listing, ignoring spaces, dashes and case

Same rules as evaluate's code_match baseline (#26), but per (listing, alert) pair, so the
re-ranker can weigh them next to the cross-encoder score. Standard library only.
"""

import re

BARCODE = re.compile(r"(?<!\d)(?:\d{8}|\d{12,14})(?!\d)")  # EAN-8, UPC-A, EAN-13, GTIN-14
MIN_MODEL_CHARS = 4  # shorter model numbers ("12", "A3") match too much by chance
FEATURES = ["barcode", "brand", "model"]  # order of feature_vector


def words(text: str | None) -> list[str]:
    """Lowercase words (letters and digits, accents kept)."""
    return re.findall(r"\w+", (text or "").lower())


def compact(text: str | None) -> str:
    """'B85-859 234' -> 'b85859234': letters and digits only, to compare model numbers."""
    return "".join(words(text))


def model_numbers(model: str | None) -> list[str]:
    """The model field can hold several numbers ('NH40081518|M1270'); keep the useful ones."""
    parts = [compact(part) for part in re.split(r"[|,;]", model or "")]
    return [p for p in parts if len(p) >= MIN_MODEL_CHARS and any(c.isdigit() for c in p)]


def contains_words(text_words: list[str], phrase_words: list[str]) -> bool:
    """True when phrase_words appear one after the other in text_words."""
    size = len(phrase_words)
    if size == 0:
        return False
    return any(text_words[i:i + size] == phrase_words for i in range(len(text_words) - size + 1))


def pair_features(listing: str, alert: dict) -> dict[str, int]:
    """0/1 features for one listing text and one candidate alert.

    alert: a validated alert (or an index reference) with barcodes, brand and model.
    """
    barcodes = set(alert.get("barcodes") or [])
    packed = compact(listing)
    return {
        "barcode": int(any(code in barcodes for code in BARCODE.findall(listing or ""))),
        "brand": int(contains_words(words(listing), words(alert.get("brand")))),
        "model": int(any(m in packed for m in model_numbers(alert.get("model")))),
    }


def feature_vector(listing: str, alert: dict) -> list[float]:
    """pair_features as a list in FEATURES order, for the re-ranker's linear layer."""
    found = pair_features(listing, alert)
    return [float(found[name]) for name in FEATURES]
