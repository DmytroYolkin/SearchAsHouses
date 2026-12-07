"""llm-guard service (#45): the review note behind the guardrails. Port 8002, for the gateway.

    POST /review  {"listing": text, "hazards": [...], "candidates": [...]}
        -> {"note": {...}, "source": "llm" | "template", "guardrails": {...}}
    GET  /health  -> status, whether the LLM and the injection classifier are on

The chain for one listing:
    G1 clean the text -> G2 injection check -> LLM with G4 schema check -> G5 citation check
    -> G6 wording check;
    G7 template note when the LLM is off, the listing is flagged, or any step fails.
The "guardrails" part of the answer says what happened (counts and reasons, never the removed
data), for logging (G8) and for the officer's page.

Env: LLM_ENABLED (default true), AZURE_OPENAI_ENDPOINT / _API_KEY / _DEPLOYMENT (from a Secret),
INJECTION_CLASSIFIER (default true; false = rules only, e.g. in tests).
Run: uvicorn llm_guard.main:app --port 8002
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from llm_guard import g4_llm
from llm_guard.g1_clean import clean
from llm_guard.g2_injection import detect, load_classifier
from llm_guard.g5_citations import check_citations
from llm_guard.g6_wording import check_wording
from llm_guard.g7_fallback import MAX_CITED, fallback_note, llm_enabled, make_note

ALERT_FIELDS = ("alert_id", "score", "product", "brand", "name", "model", "risk_types",
                "category", "danger")  # what the LLM may see of an alert


class ReviewIn(BaseModel):
    listing: str = Field(min_length=1, max_length=20000)  # G1 cuts it to 2,000 characters
    hazards: list[dict] = Field(default_factory=list)  # from the models service (/hazards)
    candidates: list[dict] = Field(default_factory=list)  # best first (/candidates + details)


def on(name: str, default: str = "true") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("false", "0", "no", "off")


def create_app(complete=None, classifier=None, load_models: bool = True) -> FastAPI:
    """The app. Tests pass a fake LLM (complete) and classifier and set load_models=False."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.complete = complete
        app.state.classifier = classifier
        if load_models:
            if app.state.complete is None and llm_enabled() and os.environ.get(
                    "AZURE_OPENAI_API_KEY"):
                app.state.complete = g4_llm.azure_client()
            if app.state.classifier is None and on("INJECTION_CLASSIFIER"):
                app.state.classifier = load_classifier()
        yield

    app = FastAPI(title="SearchAsHouses llm-guard", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "llm": bool(app.state.complete) and llm_enabled(),
                "injection_classifier": app.state.classifier is not None}

    @app.post("/review")
    def review(body: ReviewIn):
        cleaned = clean(body.listing)  # G1
        injection = detect(cleaned.text, app.state.classifier)  # G2
        alerts = [{k: c[k] for k in ALERT_FIELDS if k in c} for c in body.candidates[:MAX_CITED]]
        report = {"g1_removed": cleaned.removed, "g2_flagged": injection.flagged,
                  "g2_reasons": injection.reasons, "fallback_reason": None}

        if injection.flagged:
            note, source = fallback_note(body.hazards, alerts), "template"
            report["fallback_reason"] = "injection"
        elif app.state.complete is None or not llm_enabled():
            note, source = fallback_note(body.hazards, alerts), "template"
            report["fallback_reason"] = "llm_off"
        else:
            problem = {}

            def llm(hazards, cited):  # G4 (schema, one retry), G5 (citations), G6 (wording)
                try:
                    note = g4_llm.llm_note(cleaned.text, hazards, cited, app.state.complete)
                    return check_wording(check_citations(note, cited))
                except Exception as error:
                    problem["reason"] = type(error).__name__
                    raise

            note, source = make_note(body.hazards, alerts, llm)  # G7 on any failure
            report["fallback_reason"] = problem.get("reason")
        return {"note": note, "source": source, "guardrails": report}

    return app


app = create_app()
