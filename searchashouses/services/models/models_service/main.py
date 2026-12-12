"""Models service (#38): FastAPI around the bundle. Port 8001; only the gateway calls it.

    POST /hazards     {"text": ...}           -> risk types with score, threshold, predicted
    POST /candidates  {"text": ..., "k": 20}  -> the k best alerts: cosine `score` and, with a
                                                 re-ranker in the bundle (#70), `rerank_score`
                                                 (the order); top_score = best cosine (verdict)
    GET  /health                              -> status, bundle version, git commit, alert count
    GET  /model-info                          -> bundle version, all bundle tags, labels (#46),
                                                 alert count, the last index refresh (#66) and
                                                 the re-ranker (#70; null without one)
    POST /reload-index                        -> load the index again from the volume, after the
                                                 refresh-index CronJob added new alerts (#66)

The bundle folder comes from the env var BUNDLE_PATH and its registry version from
BUNDLE_VERSION (set in the Docker image, #39). INDEX_PATH (optional) points to the FAISS index
on a PersistentVolume instead of <bundle>/index (#51). RERANK_CANDIDATES (optional, #70): how
many FAISS candidates the re-ranker re-orders (at least k; default 10, see bundle.py; 0 = off).
Run: uvicorn models_service.main:app --port 8001
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from models_service.bundle import Bundle, from_folder

MAX_TEXT = 5000  # characters; a listing is much shorter, this only stops abuse


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)


class CandidatesIn(TextIn):
    k: int = Field(default=20, ge=1, le=50)


def create_app(bundle: Bundle | None = None) -> FastAPI:
    """The app; without a bundle it loads one from BUNDLE_PATH at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        depth = os.environ.get("RERANK_CANDIDATES")
        app.state.bundle = bundle or from_folder(os.environ["BUNDLE_PATH"],
                                                 os.environ.get("BUNDLE_VERSION", "unknown"),
                                                 os.environ.get("INDEX_PATH"),
                                                 int(depth) if depth else None)
        yield

    app = FastAPI(title="SearchAsHouses models service", lifespan=lifespan)

    @app.get("/health")
    def health():
        loaded = app.state.bundle
        return {"status": "ok", "bundle_version": loaded.version,
                "git_commit": loaded.tags.get("git_commit"), "alerts": loaded.index.ntotal}

    @app.get("/model-info")
    def model_info():
        loaded = app.state.bundle
        return {"bundle_version": loaded.version, "tags": loaded.tags, "labels": loaded.labels,
                "alerts": loaded.index.ntotal,
                "index": {"alerts": loaded.index.ntotal,
                          "refreshed_at": loaded.index_info.get("refreshed_at"),
                          "source": loaded.index_info.get("source", "bundle"),
                          "added": loaded.index_info.get("added", 0)},
                "reranker": loaded.reranker_info}

    @app.post("/reload-index")
    def reload_index():
        # Internal only (ClusterIP service): it reads files that are already on the volume.
        try:
            return app.state.bundle.reload_index()
        except (RuntimeError, OSError) as error:
            raise HTTPException(409, f"index not reloaded: {error}")

    @app.post("/hazards")
    def hazards(body: TextIn):
        return {"hazards": app.state.bundle.hazards(body.text)}

    @app.post("/candidates")
    def candidates(body: CandidatesIn):
        return app.state.bundle.candidates(body.text, body.k)

    return app


app = create_app() if os.environ.get("BUNDLE_PATH") else None
