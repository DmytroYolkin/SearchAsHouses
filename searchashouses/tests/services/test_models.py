"""Tests for the models service (#38) with a tiny fixture model: no torch, a real FAISS index."""

import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "services" / "models"))
from models_service.bundle import Bundle  # noqa: E402
from models_service.main import create_app  # noqa: E402

ALERTS = [
    {"alert_id": "A1", "text": "wooden xylophone toy with metal strips", "category": "Toys",
     "risk_types": ["Choking"]},
    {"alert_id": "A2", "text": "usb charger plug that can overheat", "category": "Electrical",
     "risk_types": ["Fire", "Electric shock"]},
    {"alert_id": "A3", "text": "adjustable ring with lead", "category": "Jewellery",
     "risk_types": ["Chemical"]},
]
LABELS = ["Chemical", "Choking", "Fire"]


def tiny_encode(texts, dims=64):
    """Tiny fixture matcher: bag of words hashed into 64 numbers."""
    vectors = np.zeros((len(texts), dims), dtype="float32")
    for row, text in enumerate(texts):
        for word in text.lower().split():
            vectors[row, zlib.crc32(word.encode()) % dims] += 1
    return vectors


def tiny_hazard(texts):
    """Tiny fixture classifier: a keyword per label gives probability 0.9, else 0.1."""
    keywords = {"Chemical": "lead", "Choking": "toy", "Fire": "overheat"}
    return [[0.9 if keywords[label] in t.lower() else 0.1 for label in LABELS] for t in texts]


@pytest.fixture
def client():
    vectors = tiny_encode([a["text"] for a in ALERTS])
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    references = [{k: a[k] for k in ("alert_id", "category", "risk_types")} for a in ALERTS]
    bundle = Bundle(encode=tiny_encode, hazard_probs=tiny_hazard, index=index,
                    references=references, labels=LABELS,
                    thresholds={"Chemical": 0.3, "Choking": 0.5, "Fire": 0.95},
                    tags={"git_commit": "d11c50e"}, version="2")
    with TestClient(create_app(bundle)) as test_client:
        yield test_client


def test_health_shows_the_bundle_version(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "bundle_version": "2", "git_commit": "d11c50e",
                               "alerts": 3}


def test_candidates_are_the_nearest_alerts(client):
    response = client.post("/candidates", json={"text": "Wooden xylophone toy for kids", "k": 2})
    assert response.status_code == 200
    found = response.json()["candidates"]
    assert len(found) == 2 and found[0]["alert_id"] == "A1"
    assert found[0]["category"] == "Toys" and 0 < found[0]["score"] <= 1
    assert found[0]["score"] >= found[1]["score"]


def test_hazards_use_the_threshold_per_risk_type(client):
    hazards = client.post("/hazards", json={"text": "toy charger that can overheat"}).json()
    by_type = {h["risk_type"]: h for h in hazards["hazards"]}
    assert by_type["Choking"]["predicted"] is True  # 0.9 >= 0.5
    assert by_type["Fire"]["score"] == 0.9 and by_type["Fire"]["predicted"] is False  # < 0.95
    assert by_type["Chemical"]["predicted"] is False  # 0.1 < 0.3
    assert [h["score"] for h in hazards["hazards"]] == sorted(
        [h["score"] for h in hazards["hazards"]], reverse=True)


def test_bad_requests_are_refused(client):
    assert client.post("/hazards", json={"text": ""}).status_code == 422
    assert client.post("/candidates", json={"text": "toy", "k": 500}).status_code == 422
    assert client.post("/candidates", json={"k": 5}).status_code == 422


def test_model_info_shows_the_bundle_tags(client):
    info = client.get("/model-info").json()
    assert info["bundle_version"] == "2" and info["tags"]["git_commit"] == "d11c50e"
    assert info["labels"] == LABELS and info["alerts"] == 3
