"""API schema tests for the gateway (#47). The models and llm-guard services are mocked with an
httpx MockTransport, so the tests need neither Docker nor models."""

import json
import re
import sys
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "services" / "gateway"))
from gateway.db import Store, officer_decisions, screenings  # noqa: E402
from gateway.main import create_app  # noqa: E402

LISTING = json.loads((PROJECT / "data" / "samples" / "listing_nl.json").read_text("utf-8"))
INFO = {"bundle_version": "2", "tags": {"verdict_threshold": "0.6324", "git_commit": "d11c50e"},
        "labels": ["Choking"], "alerts": 12135}
NOTE = {"summary": "Possible match with SR/03331/26.", "hazard_plain": "Small parts.",
        "cited_alerts": ["SR/03331/26"], "suggested_action": "review"}


class FakeServices:
    """Answers like the models service and llm-guard; records what the gateway sent."""

    def __init__(self, top_score=0.67, guard_up=True, models_up=True, reranked=None):
        self.top_score, self.guard_up, self.models_up = top_score, guard_up, models_up
        self.reranked = reranked  # a /candidates answer of a models service with a re-ranker
        self.sent = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, host = request.url.path, request.url.host
        if request.content:
            self.sent[path] = json.loads(request.content)
        if host == "models" and not self.models_up or host == "llm-guard" and not self.guard_up:
            return httpx.Response(503)
        if path == "/candidates" and self.reranked:
            return httpx.Response(200, json=self.reranked)
        if path == "/model-info" and self.reranked:
            return httpx.Response(200, json={**INFO, "reranker": {
                "model": "cross-encoder/mmarco@1427fd6", "candidates": 20}})
        if path == "/candidates":
            return httpx.Response(200, json={"candidates": [
                {"alert_id": "SR/03331/26", "score": self.top_score, "category": "Toys",
                 "risk_types": ["Choking"], "publication_date": "2026-11-20",
                 "product": "Xylophone", "brand": "Toyco", "name": None, "model": "X1",
                 "danger": "Small parts can come off.", "url": "https://example.org/a1"},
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
    assert body["versions"] == {"bundle": "2", "reranker": None}  # models service before #70


RERANKED = {"top_score": 0.67, "reranked": True, "candidates": [  # models service with #70
    {"alert_id": "A12/03411/24", "score": 0.6, "rerank_score": 3.2},
    {"alert_id": "SR/03331/26", "score": 0.67, "rerank_score": 1.1}]}


@pytest.mark.parametrize("top_score, verdict", [(0.67, "possible_match"), (0.62, "no_match")])
def test_the_reranker_orders_the_alerts_but_the_verdict_stays_on_the_best_cosine(top_score,
                                                                                 verdict):
    """#70: threshold 0.6324 was calibrated on the cosine; the first alert's 0.6 does not count."""
    services = FakeServices(reranked={**RERANKED, "top_score": top_score})
    with client_for(services) as client:
        body = client.post("/screen", json={**LISTING, "include_note": False}).json()
    assert body["verdict"] == verdict and body["top_score"] == top_score
    assert [c["alert_id"] for c in body["candidates"]] == ["A12/03411/24", "SR/03331/26"]
    assert body["candidates"][0]["rerank_score"] == 3.2
    assert body["versions"] == {"bundle": "2", "reranker": "cross-encoder/mmarco@1427fd6"}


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
        assert client.get("/model-info").json() == {**INFO, "guardrail_counts": None}  # no db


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


def screened(tmp_path):
    """A client with a SQLite store and the id of one stored screening."""
    store = Store(f"sqlite:///{tmp_path / 'feedback.db'}")
    client = client_for(FakeServices(), store)
    client.__enter__()
    screening_id = client.post("/screen", json=LISTING).json()["screening_id"]
    return client, store, screening_id


def test_feedback_stores_the_officers_decision(tmp_path):
    client, store, screening_id = screened(tmp_path)
    response = client.post("/feedback", json={
        "screening_id": screening_id, "decision": "confirmed_match",
        "matched_alert_id": "SR/03331/26", "risk_types": ["Choking"]})
    assert response.status_code == 201
    assert response.json() == {"decision_id": 1, "screening_id": screening_id}
    assert store.count(officer_decisions) == 1
    client.__exit__(None, None, None)


def test_feedback_for_an_unknown_screening_is_404(tmp_path):
    client, _, _ = screened(tmp_path)
    response = client.post("/feedback", json={"screening_id": "nope", "decision": "not_a_match"})
    assert response.status_code == 404
    client.__exit__(None, None, None)


def test_feedback_checks_the_alert_and_the_decision(tmp_path):
    client, store, screening_id = screened(tmp_path)
    wrong_alert = {"screening_id": screening_id, "decision": "confirmed_match",
                   "matched_alert_id": "SR/99999/26"}  # not one of the shown alerts
    assert client.post("/feedback", json=wrong_alert).status_code == 422
    assert client.post("/feedback", json={"screening_id": screening_id,
                                          "decision": "dangerous"}).status_code == 422
    assert store.count(officer_decisions) == 0
    client.__exit__(None, None, None)


def test_feedback_without_a_database_is_503():
    with client_for(FakeServices()) as client:
        response = client.post("/feedback", json={"screening_id": "x", "decision": "not_a_match"})
    assert response.status_code == 503


def test_candidates_show_the_alert_details_but_the_danger_text_only_goes_to_the_note():
    """#136: the index references carry product, brand, model, url and danger."""
    services = FakeServices()
    with client_for(services) as client:
        body = client.post("/screen", json=LISTING).json()
    first = body["candidates"][0]
    assert first["product"] == "Xylophone" and first["brand"] == "Toyco"
    assert first["model"] == "X1" and first["url"] == "https://example.org/a1"
    assert "danger" not in first  # long text: in the review note, not in every candidate
    assert services.sent["/review"]["candidates"][0]["danger"] == "Small parts can come off."
    assert body["candidates"][1]["product"] is None  # an old bundle without details still works


# Officer review page (#81)

def test_the_officer_page_is_served_with_a_strict_content_security_policy():
    with client_for(FakeServices()) as client:
        page = client.get("/officer")
        script = client.get("/officer/app.js")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert script.status_code == 200 and "javascript" in script.headers["content-type"]
    policy = page.headers["content-security-policy"]
    assert "default-src 'self'" in policy and "script-src" not in policy  # no inline scripts
    assert '<script src="/officer/app.js"' in page.text
    assert page.text.count("<script") == 1  # the only script is the separate file


def test_the_page_buttons_are_the_decisions_feedback_accepts():
    from typing import get_args

    from gateway.main import FeedbackIn

    with client_for(FakeServices()) as client:
        page = client.get("/officer").text
    buttons = set(re.findall(r'data-decision="([a-z_]+)"', page))
    assert buttons == set(get_args(FeedbackIn.model_fields["decision"].annotation))


def test_the_page_script_never_inserts_untrusted_text_as_html():
    with client_for(FakeServices()) as client:
        script = client.get("/officer/app.js").text
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert risky not in script
    assert 'fetch("/screen"' in script and 'fetch("/feedback"' in script


def test_what_the_page_sends_is_accepted_by_screen_and_feedback(tmp_path):
    """The same bodies as app.js builds: screen with include_note, then a confirmed match."""
    store = Store(f"sqlite:///{tmp_path / 'officer.db'}")
    with client_for(FakeServices(), store) as client:
        result = client.post("/screen", json={
            "listing_id": LISTING["listing_id"], "title": LISTING["title"],
            "description": LISTING["description"], "include_note": True}).json()
        decision = client.post("/feedback", json={
            "screening_id": result["screening_id"], "decision": "confirmed_match",
            "matched_alert_id": result["candidates"][0]["alert_id"],
            "comment": "Same xylophone as the alert photo."})
    assert result["note"]["cited_alerts"] == ["SR/03331/26"]
    assert decision.status_code == 201 and store.count(officer_decisions) == 1
