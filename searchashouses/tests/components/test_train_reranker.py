"""Unit tests for the re-ranker's exact-match features (#69)."""

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "azureml" / "components" / "train_reranker" / "src"))
import reranker_features as rf  # noqa: E402

ALERT = {"alert_id": "SR/01234/26", "brand": "Nihao-Jewelry", "model": "NH4008-1518|M12",
         "barcodes": ["5412345678901"]}


def test_barcode_brand_and_model_are_found_in_a_listing():
    listing = "NIHAO JEWELRY ketting nh4008 1518, EAN 5412345678901"
    assert rf.pair_features(listing, ALERT) == {"barcode": 1, "brand": 1, "model": 1}
    assert rf.feature_vector(listing, ALERT) == [1.0, 1.0, 1.0]


def test_near_misses_do_not_count():
    # a longer number around the barcode, the brand as part of another word, a short model
    listing = "collier nihaojewelry 54123456789012 model M12"
    assert rf.pair_features(listing, ALERT) == {"barcode": 0, "brand": 0, "model": 0}


def test_missing_alert_fields_give_zeros():
    assert rf.pair_features("any listing 12345678", {"alert_id": "X"}) == {
        "barcode": 0, "brand": 0, "model": 0}
    assert rf.model_numbers("12|A3|AB-1234") == ["ab1234"]
