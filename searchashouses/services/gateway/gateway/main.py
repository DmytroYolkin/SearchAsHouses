"""Gateway (#46): the API that BelBazaar calls. Port 8000.

    POST /screen      one listing -> possible match or not, candidate alerts, risk types, note
    POST /feedback    the officer's decision on a screening (#56)
    GET  /health      the gateway and the two services it needs
    GET  /model-info  bundle version, git commit, data versions, threshold, metrics
    GET  /officer     review page for the compliance officer (#81; gateway/officer/)

/screen:
1. listing text = title + brand + description; origin phrases are removed (as in training).
2. models service: /candidates (top 10 alerts) and /hazards, called at the same time. With a
   re-ranker in the bundle (#70) the alerts come in re-ranked order (rerank_score).
3. verdict: "possible_match" if the best alert's similarity >= the bundle's verdict threshold,
   else "no_match". It is never a decision about the product: a human reviews every match.
   The similarity is the matcher's best COSINE (top_score of /candidates), never the re-ranker
   score: evaluate calibrated the threshold on the cosine, and the re-ranker score has another
   scale. The re-ranker decides the order of the alerts shown, not the verdict.
4. only for a possible match, and only when include_note is true: llm-guard /review writes the
   note. If llm-guard is slow or down, the screening still answers (note = null).

5. one row per screening goes to the database (gateway/db.py), and its id is returned as
   screening_id for POST /feedback.
6. G8 (#63): every guardrail trigger in llm-guard's report becomes a guardrail_events row and a
   log line, with the listing ID only (gateway/g8_events.py). /model-info shows the counts.

/officer (#81): a static page (index.html + app.js) that calls /screen and /feedback from the
officer's browser. The database keeps no listing text (#55), so the page screens the listing
itself and shows listing, alerts and note side by side. Untrusted text is shown with textContent
only, and the Content-Security-Policy allows scripts from the gateway itself, not inline ones.

Env: MODELS_URL (default http://models:8001), LLM_GUARD_URL (default http://llm-guard:8002),
POSTGRES_* or DATABASE_URL for the database (optional).
Run: uvicorn gateway.main:app --port 8000
"""

import asyncio
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from gateway.db import Store, store_from_env
from gateway.g8_events import guardrail_events, log_events
from gateway.origin import strip_origin

CANDIDATES_K = 10  # alerts asked from the models service
SHOWN = 5  # alerts returned to BelBazaar
NOTE_TIMEOUT = 10.0  # seconds for llm-guard; slower -> no note
MODELS_TIMEOUT = 10.0
OFFICER_DIR = Path(__file__).parent / "officer"  # the review page (#81)
PAGE_HEADERS = {  # scripts only from the gateway itself; no framing by other sites
    "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                               "frame-ancestors 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff"}


class ListingIn(BaseModel):
    listing_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=300)
    description: str = Field(default="", max_length=5000)
    brand: str | None = Field(default=None, max_length=100)
    language: Literal["nl", "fr", "en"] | None = None
    include_note: bool = True  # false: no LLM note (used to measure latency without it)


class FeedbackIn(BaseModel):
    """The compliance officer's decision on one screening (#56)."""

    screening_id: str = Field(min_length=1, max_length=36)
    decision: Literal["confirmed_match", "not_a_match", "needs_more_info"]
    matched_alert_id: str | None = Field(default=None, max_length=30)  # must be a shown alert
    risk_types: list[str] = Field(default_factory=list, max_length=20)  # confirmed risk types
    comment: str | None = Field(default=None, max_length=1000)  # no personal data, please


class Candidate(BaseModel):
    alert_id: str
    score: float  # matcher cosine similarity
    rerank_score: float | None = None  # re-ranker score (#70): the order; null without one
    category: str | None = None
    risk_types: list[str] = []
    publication_date: str | None = None
    product: str | None = None  # alert details from the index references (#136)
    brand: str | None = None
    name: str | None = None
    model: str | None = None
    url: str | None = None  # the alert on the Safety Gate website


class Hazard(BaseModel):
    risk_type: str
    score: float


class Versions(BaseModel):
    """What answered this screening (#70)."""

    bundle: str
    reranker: str | None  # "<base model>@<revision>" when the re-ranker ordered the alerts


class ScreenOut(BaseModel):
    listing_id: str
    verdict: Literal["possible_match", "no_match"]
    top_score: float | None
    verdict_threshold: float
    candidates: list[Candidate]
    hazards: list[Hazard]  # only the risk types above their own threshold
    note: dict | None
    note_source: Literal["llm", "template", "not_requested", "no_match", "unavailable"]
    guardrails: dict | None
    bundle_version: str
    versions: Versions
    latency_ms: int
    screening_id: str | None  # for POST /feedback (#56); null without a database


def listing_text(listing: ListingIn) -> str:
    parts = [listing.title, listing.brand or "", listing.description]
    return strip_origin(". ".join(p for p in parts if p))


def create_app(transport: httpx.AsyncBaseTransport | None = None,
               store: Store | None = None) -> FastAPI:
    """The app; tests pass a mock transport and a SQLite store instead of the real services."""
    models_url = os.environ.get("MODELS_URL", "http://models:8001")
    guard_url = os.environ.get("LLM_GUARD_URL", "http://llm-guard:8002")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = store if store is not None else store_from_env()  # None: no database
        async with httpx.AsyncClient(transport=transport) as client:
            app.state.http = client
            yield

    app = FastAPI(title="SearchAsHouses gateway", lifespan=lifespan)

    async def get_json(url: str, timeout: float = MODELS_TIMEOUT) -> dict:
        response = await app.state.http.get(url, timeout=timeout)
        response.raise_for_status()
        return response.json()

    async def post_json(url: str, body: dict, timeout: float = MODELS_TIMEOUT) -> dict:
        response = await app.state.http.post(url, json=body, timeout=timeout)
        response.raise_for_status()
        return response.json()

    @app.post("/screen", response_model=ScreenOut)
    async def screen(listing: ListingIn):
        started = time.perf_counter()
        text = listing_text(listing)
        try:
            found, hazards, info = await asyncio.gather(
                post_json(f"{models_url}/candidates", {"text": text, "k": CANDIDATES_K}),
                post_json(f"{models_url}/hazards", {"text": text}),
                get_json(f"{models_url}/model-info"))
        except httpx.HTTPError as error:
            raise HTTPException(503, f"models service unavailable: {type(error).__name__}")
        candidates = found["candidates"]
        threshold = float(info["tags"]["verdict_threshold"])
        # The verdict uses the best cosine of the search (calibrated threshold), also when the
        # re-ranker put another alert first. A models service before #70 has no top_score.
        top = found.get("top_score")
        if top is None and candidates:
            top = max(c["score"] for c in candidates)
        reranker = (info.get("reranker") or {}).get("model") if found.get("reranked") else None
        verdict = "possible_match" if top is not None and top >= threshold else "no_match"
        predicted = [h for h in hazards["hazards"] if h["predicted"]]

        note, source, guardrails = None, "no_match", None
        if verdict == "possible_match" and not listing.include_note:
            source = "not_requested"
        elif verdict == "possible_match":
            body = {"listing": f"{listing.title}. {listing.description}",
                    "hazards": hazards["hazards"], "candidates": candidates}
            try:
                review = await post_json(f"{guard_url}/review", body, timeout=NOTE_TIMEOUT)
                note, source, guardrails = review["note"], review["source"], review["guardrails"]
            except httpx.HTTPError:
                source = "unavailable"  # the match is still shown, without a note
        shown = [{"risk_type": h["risk_type"], "score": h["score"]} for h in predicted]
        latency = round((time.perf_counter() - started) * 1000)
        screening_id = None
        events = guardrail_events(guardrails, source)  # G8
        if app.state.store is not None:  # one row per screening, no listing or note text (#55)
            screening_id = await asyncio.to_thread(app.state.store.add_screening, {
                "listing_id": listing.listing_id, "verdict": verdict, "top_score": top,
                "verdict_threshold": threshold, "note_source": source, "hazards": shown,
                "top_alerts": [{"alert_id": c["alert_id"], "score": c["score"]}
                               for c in candidates[:SHOWN]],
                "bundle_version": info["bundle_version"],
                "git_commit": info["tags"].get("git_commit"), "latency_ms": latency})
            await asyncio.to_thread(app.state.store.add_events, screening_id,
                                    listing.listing_id, events)
        log_events(listing.listing_id, screening_id, events)
        return ScreenOut(
            listing_id=listing.listing_id, verdict=verdict, top_score=top,
            verdict_threshold=threshold, candidates=candidates[:SHOWN], hazards=shown,
            note=note, note_source=source, guardrails=guardrails,
            bundle_version=info["bundle_version"],
            versions=Versions(bundle=info["bundle_version"], reranker=reranker),
            latency_ms=latency, screening_id=screening_id)

    @app.post("/feedback", status_code=201)
    async def feedback(body: FeedbackIn):
        """Store the decision; it goes back into training through the officer_decisions table."""
        store = app.state.store
        if store is None:
            raise HTTPException(503, "no database configured")
        screening = await asyncio.to_thread(store.get_screening, body.screening_id)
        if screening is None:
            raise HTTPException(404, f"unknown screening_id {body.screening_id}")
        shown = {a["alert_id"] for a in screening["top_alerts"] or []}
        if body.matched_alert_id and body.matched_alert_id not in shown:
            raise HTTPException(422, "matched_alert_id is not one of this screening's alerts")
        decision_id = await asyncio.to_thread(store.add_decision, body.screening_id, {
            "decision": body.decision, "matched_alert_id": body.matched_alert_id,
            "risk_types": body.risk_types, "comment": body.comment})
        return {"decision_id": decision_id, "screening_id": body.screening_id}

    @app.get("/officer", response_class=HTMLResponse, include_in_schema=False)
    async def officer_page():
        page = (OFFICER_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(page, headers=PAGE_HEADERS)

    @app.get("/officer/app.js", include_in_schema=False)
    async def officer_script():
        script = (OFFICER_DIR / "app.js").read_text(encoding="utf-8")
        return Response(script, media_type="text/javascript", headers=PAGE_HEADERS)

    @app.get("/health")
    async def health():
        status = {}
        for name, url in (("models", models_url), ("llm_guard", guard_url)):
            try:
                await get_json(f"{url}/health", timeout=3.0)
                status[name] = "ok"
            except httpx.HTTPError:
                status[name] = "unavailable"
        overall = "ok" if status["models"] == "ok" else "degraded"  # the note is optional
        return {"status": overall, **status}

    @app.get("/model-info")
    async def model_info():
        try:
            info = await get_json(f"{models_url}/model-info")
        except httpx.HTTPError as error:
            raise HTTPException(503, f"models service unavailable: {type(error).__name__}")
        store = app.state.store  # G8 counts per guardrail; null without a database
        info["guardrail_counts"] = (await asyncio.to_thread(store.guardrail_counts)
                                    if store is not None else None)
        return info

    return app


app = create_app()
