"""Schema test for the hand-written test listings (#34, #35): data/samples/handwritten/<lang>.jsonl.

Each line is one BelBazaar listing in the /screen format (listing_id, language, brand, title,
description) plus alert_id: the Safety Gate alert it was written from (the right answer).
"""

import json
import re
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
FOLDER = PROJECT / "data" / "samples" / "handwritten"
FIELDS = {"listing_id", "language", "brand", "title", "description", "alert_id"}
REFERENCE = re.compile(r"[A-Z]{1,4}\d{0,2}/\d{4,6}/\d{2}")  # the Safety Gate ID formats (G5, #44)
LANGUAGES = ["nl", "fr"]
# Origin phrases: the gateway removes them, evaluate (#35) does not, so the listings hold none.
ORIGIN = re.compile(r"\b(made in|gemaakt in|geproduceerd in|herkomst|"
                    r"fabriqué en|fabriqué au|fabriqué aux|origine)\b", re.IGNORECASE)
PER_LANGUAGE = 25


def read(language: str) -> list[dict]:
    with (FOLDER / f"{language}.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_listing_has_the_fields_and_an_alert(language):
    rows = read(language)
    assert len(rows) == PER_LANGUAGE
    for number, row in enumerate(rows, 1):
        assert set(row) == FIELDS, row["listing_id"]
        assert row["listing_id"] == f"HW-{language.upper()}-{number:02d}"
        assert row["language"] == language
        assert REFERENCE.fullmatch(row["alert_id"]), row["alert_id"]
        assert row["brand"] is None or 0 < len(row["brand"]) <= 100
        assert 0 < len(row["title"]) <= 300 and 0 < len(row["description"]) <= 5000


@pytest.mark.parametrize("language", LANGUAGES)
def test_no_origin_phrases(language):
    for row in read(language):
        assert not ORIGIN.search(row["title"] + " " + row["description"]), row["listing_id"]


def test_every_alert_is_used_once():
    alerts = [row["alert_id"] for language in LANGUAGES for row in read(language)]
    assert len(alerts) == len(set(alerts))


@pytest.mark.parametrize("language", LANGUAGES)
def test_listings_are_valid_screen_requests(language):
    """The gateway's own request model accepts every listing (without alert_id)."""
    pytest.importorskip("fastapi")
    sys.path.insert(0, str(PROJECT / "services" / "gateway"))
    from gateway.main import ListingIn

    for row in read(language):
        listing = ListingIn(**{k: v for k, v in row.items() if k != "alert_id"})
        assert listing.language == language
