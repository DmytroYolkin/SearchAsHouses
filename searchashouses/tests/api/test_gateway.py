"""API schema tests for the gateway (#47). The models and llm-guard services are mocked with an
httpx MockTransport, so the tests need neither Docker nor models."""

import json
import sys
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "services" / "gateway"))
from gateway.db import Store, screenings  # noqa: E402
from gateway.main import create_app  # noqa: E402

LISTING = json.loads((PROJECT / "data" / "samples" / "listing_nl.json").read_text("utf-8"))
INFO = {"bundle_version": "2", "tags": {"verdict_threshold": "0.6324", "git_commit": "d11c50e"},
        "labels": ["Choking"], "alerts": 12135}
NOTE = {"summary": "Possible match with SR/03331/26.", "hazard_plain": "Small parts.",
        "cited_alerts": ["SR/03331/26"], "suggested_action": "review"}


class FakeServices:
    """Answers like the models service and llm-guard; records what the gateway sent."""

    def __init__(self, top_score=0.67, guard_up=True, models_up=True):
        self.top_score, self.guard_up, self.models_up = top_score, guard_up, models_up
        self.sent = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, host = request.url.path, request.url.host
        if request.content:
            self.sent[path] = json.loads(request.content)
        if host == "models" and not self.models_up or host == "llm-guard" and not self.guard_up:
            return httpx.Response(503)
        if path == "/candidates":
            return httpx.Response(200, json={"candidates": [
                {"alert_id": "SR/03331/26", "score": self.top_score, "category": "Toys",
                 "risk_types": ["Choking"], "publication_date": "2026-11-20"},
                {"alert_id": "A12/03411/24", "score": 0.41}]})
        if path == "/hazards":
            return httpx.Response(200, json={"hazards": [
                {"risk_type": "Choking", "score": 0.9, "threshold": 0.55, "predicted": True},
                {"risk_type": "Fire", "score": 0.1, "threshold": 0.4, "predicted": False}]})
        if path == "/model-info":
            return httpx.Response(200, json=INFO)
        if path == "/review":
            return httpx.Response(200, json={"note": NOTE, "source": "llm", "guardrails": {
                "g1_removed": {}, "g2_flagged": False, "g2_reasons": [], "fallback_reason": None}})
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(404)


def client_for(services, store=None):
    return TestClient(create_app(transport=httpx.MockTransport(services), store=store))


def test_a_possible_match_gets_alerts_hazards_and_a_note():
    services = FakeServices()
    with client_for(services) as client:
        response = client.post("/screen", json=LISTING)
    assert response.status_code == 200
    body = response.json()
    assert body["verdict"] == "possible_match" and body["verdict_threshold"] == 0.6324
    assert body["candidates"][0]["alert_id"] == "SR/03331/26" and body["bundle_version"] == "2"
    assert body["hazards"] == [{"risk_type": "Choking", "score": 0.9}]  # only predicted ones
    assert body["note"] == NOTE and body["note_source"] == "llm"
    assert "Gemaakt in China" not in services.sent["/candidates"]["text"]  # origin removed


def test_no_match_never_calls_the_llm():
    services = FakeServices(top_score=0.5)
    with client_for(services) as client:
        body = client.post("/screen", json=LISTING).json()
    assert body["verdict"] == "no_match" and body["note"] is None
    assert body["note_source"] == "no_match" and "/review" not in services.sent


def test_include_note_false_skips_the_note():
    services = FakeServices()
    with client_for(services) as client:
        body = client.post("/screen", json={**LISTING, "include_note": False}).json()
    assert body["note_source"] == "not_requested" and "/review" not in services.sent


def test_llm_guard_down_still_answers():
    with client_for(FakeServices(guard_up=False)) as client:
        response = client.post("/screen", json=LISTING)
    assert response.status_code == 200
    assert response.json()["note_source"] == "unavailable"


def test_models_down_is_503_and_health_degraded():
    with client_for(FakeServices(models_up=False)) as client:
        assert client.post("/screen", json=LISTING).status_code == 503
        assert client.get("/health").json() == {"status": "degraded", "models": "unavailable",
                                                "llm_guard": "ok"}
        assert client.get("/model-info").status_code == 503


def test_health_and_model_info():
    with client_for(FakeServices()) as client:
        assert client.get("/health").json() == {"status": "ok", "models": "ok", "llm_guard": "ok"}
        assert client.get("/model-info").json() == INFO


@pytest.mark.parametrize("change", [
    {"title": None},  # missing field (removed below)
    {"listing_id": 123},  # wrong type
    {"include_note": "maybe"},  # wrong type
    {"language": "de"},  # not nl/fr/en
    {"title": "x" * 301},  # title too long
    {"description": "y" * 5001},  # text too long
])
def test_bad_requests_get_422(change):
    body = {**LISTING, **change}
    if change.get("title", "") is None:
        body.pop("title")
    with client_for(FakeServices()) as client:
        assert client.post("/screen", json=body).status_code == 422


def test_every_screening_is_stored_with_its_id(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'gateway.db'}")
    with client_for(FakeServices(), store) as client:
        body = client.post("/screen", json=LISTING).json()
    assert store.count(screenings) == 1
    saved = store.get_screening(body["screening_id"])
    assert saved["listing_id"] == LISTING["listing_id"] and saved["verdict"] == "possible_match"
    assert saved["git_commit"] == "d11c50e"


def test_without_a_database_the_screening_id_is_null():
    with client_for(FakeServices()) as client:
        assert client.post("/screen", json=LISTING).json()["screening_id"] is None
