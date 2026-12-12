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
    body = response.json()
    found = body["candidates"]
    assert len(found) == 2 and found[0]["alert_id"] == "A1"
    assert found[0]["category"] == "Toys" and 0 < found[0]["score"] <= 1
    assert found[0]["score"] >= found[1]["score"]
    assert body["top_score"] == found[0]["score"] and body["reranked"] is False
    assert "rerank_score" not in found[0]  # no re-ranker in this bundle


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
    assert info["reranker"] is None  # a bundle without reranker/


def tiny_rerank(text, alerts, cosines):
    """Tiny fixture re-ranker: one point per listing word in the alert text + a barcode bonus."""
    words = set(text.lower().split())
    return [len(words & set(a["text"].lower().split())) + 10 * bool(set(a["barcodes"]) & words)
            for a in alerts]


def reranked_client(with_texts=True):
    vectors = tiny_encode([a["text"] for a in ALERTS])
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    barcodes = {"A3": ["5412345678901"]}
    references = [{"alert_id": a["alert_id"], "category": a["category"],
                   **({"text": a["text"], "barcodes": barcodes.get(a["alert_id"], [])}
                      if with_texts else {})} for a in ALERTS]
    bundle = Bundle(encode=tiny_encode, hazard_probs=tiny_hazard, index=index,
                    references=references, labels=LABELS, thresholds={}, version="11",
                    rerank=tiny_rerank, rerank_depth=3,
                    reranker_info={"model": "tiny@0000000", "candidates": 3, "weights": {}})
    return TestClient(create_app(bundle))


def test_the_reranker_orders_the_candidates_but_the_top_score_stays_the_best_cosine():
    """#70: a barcode in the listing puts A3 first, although its cosine is lower."""
    with reranked_client() as client:
        body = client.post("/candidates", json={"text": "wooden toy 5412345678901",
                                                "k": 2}).json()
        info = client.get("/model-info").json()
    found = body["candidates"]
    assert body["reranked"] is True and found[0]["alert_id"] == "A3"
    assert found[0]["rerank_score"] >= found[1]["rerank_score"]
    assert len(found) == 2  # k after re-ranking the top 3 (rerank_depth)
    cosines = [c["score"] for c in found]
    assert body["top_score"] > cosines[0]  # the best cosine (A1) is still the verdict score
    assert all("text" not in c and "barcodes" not in c for c in found)  # kept in the service
    assert info["reranker"]["model"] == "tiny@0000000"


def test_an_index_without_alert_texts_keeps_the_cosine_order():
    """Bundles before #70 have no text in the references: no re-ranking, no error."""
    with reranked_client(with_texts=False) as client:
        body = client.post("/candidates", json={"text": "wooden toy 5412345678901",
                                                "k": 2}).json()
    assert body["reranked"] is False and body["candidates"][0]["alert_id"] == "A1"
    assert body["candidates"][0]["score"] == body["top_score"]


def test_the_service_scores_with_train_rerankers_own_code():
    """rerank_function wraps reranker_model.score of train_reranker (#69): same features."""
    torch = pytest.importorskip("torch")  # needs torch + transformers: runs locally, skipped in CI
    transformers = pytest.importorskip("transformers")
    from models_service.bundle import add_component_code, rerank_function

    add_component_code("train_reranker")
    import reranker_model as rm

    config = transformers.XLMRobertaConfig(vocab_size=64, hidden_size=8, num_hidden_layers=1,
                                           num_attention_heads=2, intermediate_size=16,
                                           max_position_embeddings=80, num_labels=1)
    cross_encoder = transformers.XLMRobertaForSequenceClassification(config).eval()

    def tokenizer(queries, texts, **_):
        ids = [[2 + ord(c) % 60 for c in (q + " " + t)[:40]] for q, t in zip(queries, texts)]
        width = max(len(row) for row in ids)
        padded = [row + [1] * (width - len(row)) for row in ids]
        return {"input_ids": torch.tensor(padded),
                "attention_mask": torch.tensor([[int(t != 1) for t in row] for row in padded])}

    model = rm.Reranker(cross_encoder, tokenizer, max_length=40)
    with torch.no_grad():
        model.combine.weight[0, rm.INPUTS.index("barcode")] = 5.0
    rerank = rerank_function(model)
    alerts = [{"alert_id": "A", "text": "Ring.", "barcodes": ["5412345678901"]},
              {"alert_id": "B", "text": "Ring.", "barcodes": []}]
    scores = rerank("ring EAN 5412345678901", alerts, [0.5, 0.5])
    assert scores[0] == pytest.approx(scores[1] + 5.0, abs=1e-4)
