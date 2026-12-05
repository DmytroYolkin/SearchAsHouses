"""Remove "made in <country>" phrases from a listing before matching (#46).

The matcher was trained on texts without origin phrases (build_pairs, #20), so it cannot learn
"made in China = dangerous". The gateway removes them in the same way at inference. The triggers
and short names are copied from build_pairs; its country list came from the alerts themselves,
so here the 39 most common origin values of the 12,135 alerts are listed (they cover 10,775 of
them; most of the rest have no origin).
"""

import re

ORIGIN_TRIGGERS = [  # English, Dutch, French (as in build_pairs)
    "made in", "manufactured in", "produced in", "assembled in", "imported from",
    "ships from", "shipped from", "shipping from", "dispatched from",
    "country of origin:", "country of origin", "origin:",
    "gemaakt in", "geproduceerd in", "vervaardigd in", "verzonden vanuit", "verzonden uit",
    "herkomst:", "fabriqué en", "fabriqué au", "fabriqué aux", "fabriqué à",
    "expédié de", "expédié depuis", "origine :", "origine:",
]
COUNTRIES = [  # the most common origins in the alerts + the short names of build_pairs
    "People's Republic of China", "Italy", "Germany", "France", "Spain", "Poland",
    "United Kingdom", "United States", "Türkiye", "The Netherlands", "Netherlands", "Czechia",
    "India", "Japan", "Hong Kong", "Republic of Korea", "South Korea", "Korea",
    "United Arab Emirates", "Sweden", "Belgium", "Austria", "Pakistan", "Hungary", "Portugal",
    "Lithuania", "Denmark", "Romania", "Switzerland", "Thailand", "Brazil", "Ukraine", "Vietnam",
    "Estonia", "Greece", "Slovenia", "South Africa", "Ivory Coast", "Bulgaria", "Slovakia",
    "San Marino", "Finland",
    "China", "PRC", "P.R.C.", "P.R. China", "Chine", "Taiwan", "Inde", "Turkey", "Turkije",
    "Turquie", "Viet Nam", "Bangladesh", "Italië", "Italie", "Duitsland", "Allemagne",
    "Frankrijk", "Spanje", "Espagne", "Polen", "Pologne", "Nederland", "Belgique", "België",
    "EU", "Europe", "USA", "UK",
]
_trigger = "|".join(re.escape(t) for t in sorted(ORIGIN_TRIGGERS, key=len, reverse=True))
_country = "|".join(re.escape(c) for c in sorted(set(COUNTRIES), key=len, reverse=True))
ORIGIN = re.compile(rf"\b(?:{_trigger})\s*(?:the\s+)?(?:{_country})(?![\w])\.?", re.IGNORECASE)


def strip_origin(text: str) -> str:
    """The text without origin phrases (the same clean-up of spaces as build_pairs)."""
    cleaned = ORIGIN.sub(" ", text or "")
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" ,;-")
