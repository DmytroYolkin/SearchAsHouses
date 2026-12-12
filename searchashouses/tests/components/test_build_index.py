"""Unit tests for build_index (#23) with a tiny fake encoder, so CI needs faiss but no torch."""

import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")  # in requirements-dev.txt and the train-cpu image
PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "azureml" / "components" / "build_index" / "src"))
import build_index as bi  # noqa: E402

DOCUMENTS = [
    {"alert_id": "A1", "text": "Wooden xylophone with metal strips", "category": "Toys",
     "risk_types": ["Choking"], "publication_date": "2026-01-10", "split": "train"},
    {"alert_id": "A2", "text": "USB charger that can overheat", "category": "Electrical",
     "risk_types": ["Fire"], "publication_date": "2026-02-01", "split": "train"},
    {"alert_id": "A3", "text": "Adjustable ring with lead", "category": "Jewellery",
     "risk_types": ["Chemical"], "publication_date": "2026-11-13", "split": "test"},
]


def fake_encode(texts, dims=64):
    """Bag of words: every word adds 1 to one of 64 positions (a stable hash)."""
    vectors = np.zeros((len(texts), dims), dtype="float32")
    for row, text in enumerate(texts):
        for word in text.lower().split():
            vectors[row, zlib.crc32(word.encode()) % dims] += 1
    return vectors


def test_an_alerts_own_text_returns_that_alert_first(tmp_path):
    index = bi.build([d["text"] for d in DOCUMENTS], fake_encode)
    references = [{f: d[f] for f in bi.REFERENCE_FIELDS} for d in DOCUMENTS]
    results = bi.search(index, references, [d["text"] for d in DOCUMENTS], fake_encode, k=2)
    assert [r[0][0] for r in results] == ["A1", "A2", "A3"]
    assert all(abs(r[0][1] - 1.0) < 1e-5 for r in results)  # cosine of a text with itself = 1

    bi.save(index, references, tmp_path, {"alerts": 3})
    loaded, loaded_refs = bi.load(tmp_path)
    assert loaded.ntotal == 3 and loaded_refs == references
    again = bi.search(loaded, loaded_refs, ["wooden xylophone"], fake_encode, k=1)
    assert again[0][0][0] == "A1"


def test_references_carry_the_alert_details_in_index_order():
    """#136: product, brand, name, model, danger and url from the validated alerts."""
    alerts = [
        {"alert_id": "A2", "product": "Charger", "brand": "Voltix", "name": None,
         "model": "VX-2", "danger": "The charger can overheat.", "url": "https://example.org/a2",
         "description": "not copied"},
        {"alert_id": "A1", "product": "Xylophone", "brand": "Toyco", "name": "Music fun",
         "model": "X1", "danger": "Small parts can come off.", "url": "https://example.org/a1",
         "barcodes": ["5412345678901"]},
    ]
    references = bi.make_references(DOCUMENTS, alerts)
    assert [r["alert_id"] for r in references] == ["A1", "A2", "A3"]  # = index rows
    assert references[0]["danger"] == "Small parts can come off."
    assert references[1]["brand"] == "Voltix" and references[1]["url"] == "https://example.org/a2"
    assert references[0]["category"] == "Toys" and references[0]["risk_types"] == ["Choking"]
    assert set(references[0]) == (set(bi.REFERENCE_FIELDS) | set(bi.DETAIL_FIELDS)
                                  | set(bi.RERANK_FIELDS))
    assert references[2]["danger"] is None  # an alert without details keeps its reference


def test_references_carry_what_the_reranker_reads():
    """#70: the embedded alert text and the barcodes, for the re-ranker in the models service."""
    alerts = [{"alert_id": "A1", "brand": "Toyco", "barcodes": ["5412345678901"]},
              {"alert_id": "A2", "brand": "Voltix", "barcodes": []}]
    references = bi.make_references(DOCUMENTS, alerts)
    assert references[0]["text"] == "Wooden xylophone with metal strips"  # = the indexed text
    assert references[0]["barcodes"] == ["5412345678901"]
    assert references[1]["barcodes"] == [] and references[2]["barcodes"] == []  # never None
