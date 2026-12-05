"""Gateway (#46): the API that BelBazaar calls. Port 8000.

    POST /screen      one listing -> possible match or not, candidate alerts, risk types, note
    GET  /health      the gateway and the two services it needs
    GET  /model-info  bundle version, git commit, data versions, threshold, metrics

/screen:
1. listing text = title + brand + description; origin phrases are removed (as in training).
2. models service: /candidates (top 10 alerts) and /hazards, called at the same time.
3. verdict: "possible_match" if the best alert's similarity >= the bundle's verdict threshold,
   else "no_match". It is never a decision about the product: a human reviews every match.
4. only for a possible match, and only when include_note is true: llm-guard /review writes the
   note. If llm-guard is slow or down, the screening still answers (note = null).

5. one row per screening goes to the database (gateway/db.py), and its id is returned as
   screening_id for POST /feedback.

Env: MODELS_URL (default http://models:8001), LLM_GUARD_URL (default http://llm-guard:8002),
POSTGRES_* or DATABASE_URL for the database (optional).
Run: uvicorn gateway.main:app --port 8000
"""

import asyncio
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from gateway.db import Store, store_from_env
from gateway.origin import strip_origin

CANDIDATES_K = 10  # alerts asked from the models service
SHOWN = 5  # alerts returned to BelBazaar
NOTE_TIMEOUT = 10.0  # seconds for llm-guard; slower -> no note
MODELS_TIMEOUT = 10.0


class ListingIn(BaseModel):
    listing_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=300)
    description: str = Field(default="", max_length=5000)
    brand: str | None = Field(default=None, max_length=100)
    language: Literal["nl", "fr", "en"] | None = None
    include_note: bool = True  # false: no LLM note (used to measure latency without it)


class Candidate(BaseModel):
    alert_id: str
    score: float
    category: str | None = None
    risk_types: list[str] = []
    publication_date: str | None = None


class Hazard(BaseModel):
    risk_type: str
    score: float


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
        top = candidates[0]["score"] if candidates else None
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
        if app.state.store is not None:  # one row per screening, no listing or note text (#55)
            screening_id = await asyncio.to_thread(app.state.store.add_screening, {
                "listing_id": listing.listing_id, "verdict": verdict, "top_score": top,
                "verdict_threshold": threshold, "note_source": source, "hazards": shown,
                "top_alerts": [{"alert_id": c["alert_id"], "score": c["score"]}
                               for c in candidates[:SHOWN]],
                "bundle_version": info["bundle_version"],
                "git_commit": info["tags"].get("git_commit"), "latency_ms": latency})
        return ScreenOut(
            listing_id=listing.listing_id, verdict=verdict, top_score=top,
            verdict_threshold=threshold, candidates=candidates[:SHOWN], hazards=shown,
            note=note, note_source=source, guardrails=guardrails,
            bundle_version=info["bundle_version"], latency_ms=latency,
            screening_id=screening_id)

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
            return await get_json(f"{models_url}/model-info")
        except httpx.HTTPError as error:
            raise HTTPException(503, f"models service unavailable: {type(error).__name__}")

    return app


app = create_app()
