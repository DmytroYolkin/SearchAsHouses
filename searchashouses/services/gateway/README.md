# services/gateway

The API that BelBazaar calls (#46), FastAPI on port 8000. It calls the models service (port 8001) and llm-guard (port 8002); BelBazaar never talks to those directly.

## Endpoints
| Endpoint | What |
|---|---|
| `POST /screen` | One listing -> `verdict` (`possible_match` / `no_match`), `top_score`, `verdict_threshold`, top 5 `candidates` (each with `score` = cosine and `rerank_score`, #70), predicted `hazards`, `note` + `note_source`, `guardrails`, `bundle_version`, `versions` (`bundle`, `reranker`), `latency_ms` |
| `POST /feedback` | the officer's decision on a screening -> `201 {decision_id, screening_id}`; 404 for an unknown screening, 503 without a database (#56) |
| `GET /health` | `status` (`ok`, or `degraded` when the models service is down) and the state of both services |
| `GET /model-info` | bundle version and all bundle tags (git commit, data versions, threshold, metrics) from the models service |
| `GET /officer` | review page for the compliance officer (#81): http://localhost:8080/officer on the cluster |

Request body of `/screen` (`data/samples/listing_nl.json`): `listing_id`, `title` (1-300 characters), `description` (up to 5,000), optional `brand`, `language` (`nl`/`fr`/`en`), `include_note` (default true).

## How /screen works
1. Listing text = title + brand + description, with "made in <country>" phrases removed (`gateway/origin.py`, the same rules as build_pairs, because the matcher was trained without them).
2. The models service: `/candidates` (top 10), `/hazards` and `/model-info`, called at the same time.
3. Verdict: `possible_match` when the best alert's similarity >= the bundle's `verdict_threshold` (bundle 2: 0.6324), else `no_match`. It is never a decision about the product: a compliance officer reviews every possible match.
   - Re-ranker (#70): when the bundle has one, the models service returns the alerts in re-ranked order (`rerank_score`), and `versions.reranker` names it (`null` otherwise). The verdict still uses the best **cosine** of the search (`top_score` from `/candidates`), because evaluate calibrated the threshold on the cosine and the re-ranker score has another scale. The re-ranker only decides which alerts come first (and so which ones the note cites).
4. Only for a possible match (and `include_note: true`): llm-guard `/review` writes the note (10 s timeout). If llm-guard is slow or down, the screening still answers with `note_source: unavailable`. No match -> no LLM call.

Env: `MODELS_URL` (default `http://models:8001`), `LLM_GUARD_URL` (default `http://llm-guard:8002`).

## Run all three services locally with Docker
From the repo root, after building the three images (see each service's README):
```bash
docker network create sah
docker run -d --name models --network sah searchashouses-models:2
docker run -d --name llm-guard --network sah -e AZURE_OPENAI_ENDPOINT -e AZURE_OPENAI_API_KEY -e AZURE_OPENAI_DEPLOYMENT searchashouses-llm-guard:1
docker run -d --name gateway --network sah -p 8000:8000 searchashouses-gateway:1
curl -X POST localhost:8000/screen -H "Content-Type: application/json" -d @searchashouses/data/samples/listing_nl.json
```
Measured (#46): the Dutch sample gets `possible_match` with SR/03331/26 (the recalled Flying Tiger xylophone), Choking 0.90 and an LLM note, in 1.95 s. Without the note it takes about 0.3 s. An office chair gets `no_match`. Image size 144 MB.

Tests: `pytest searchashouses/tests/api` (#47). The models service and llm-guard are mocked with an httpx MockTransport. The tests cover a possible match, no match (no LLM call), `include_note: false`, llm-guard down, models down (503, degraded), and six 422 cases. CI runs them, because `pyproject.toml` points pytest at `searchashouses/tests`.

## Database (#55)
`gateway/db.py` (SQLAlchemy Core) writes **one row per /screen** to the table `screenings`, and `/screen` returns its id as `screening_id` (needed by `/feedback`, #56).
- **Columns:** id (UUID), listing_id, created_at, verdict, top_score, verdict_threshold, top_alerts, hazards, note_source, bundle_version, git_commit, latency_ms.
- **No personal data:** the listing text and the note text are never stored.
- **Connection:** from `DATABASE_URL`, or `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` + `POSTGRES_HOST`. In Kubernetes these come from the Secret `postgres-secrets` and the ConfigMap. Without them the gateway runs without a database (`screening_id: null`).
- The tables are created at start (`create_all`). The tests use a temporary SQLite file (`tests/services/test_db.py`).
- Measured (#55): five `/screen` calls through the ingress all returned HTTP 200 with a `screening_id`, and the `screenings` table grew by one row per call.

## Officer feedback (#56)
`POST /feedback` stores a compliance officer's decision in the table `officer_decisions`, linked to the screening. The feedback loop then exports these rows for the next training run (#67).

| Field | Rule |
|---|---|
| `screening_id` | from `/screen`; unknown -> 404 |
| `decision` | `confirmed_match`, `not_a_match` or `needs_more_info`; anything else -> 422 |
| `matched_alert_id` | optional; must be one of the alerts that screening showed, else 422 |
| `risk_types` | optional list of confirmed risk types |
| `comment` | optional, up to 1,000 characters; officers are asked not to write personal data |

Without a database the endpoint answers 503.

```bash
curl -X POST localhost:8080/feedback -H "Content-Type: application/json" -d '{"screening_id": "<id>", "decision": "confirmed_match", "matched_alert_id": "SR/03331/26", "risk_types": ["Choking"]}'
```

## Officer review page (#81)
`GET /officer` serves a simple page (`gateway/officer/index.html` + `app.js`, no framework):
1. The officer enters or pastes the listing and clicks **Screen listing**. The page calls `POST /screen` with `include_note: true`. The database keeps no listing text (#55), so the page screens the listing itself instead of loading an old screening.
2. Three columns side by side: the listing with the verdict (top similarity vs the bundle threshold), the top 5 alerts (the alerts cited in the note are highlighted; each links to Safety Gate), and the note with its source (`llm` / `template` / ...) and the predicted risk types.
3. **Confirmed match** (needs the matched alert), **Not a match** and **Needs more info** call `POST /feedback` with the screening ID and an optional comment. After one decision is stored, the buttons are disabled.

Safety:
- Seller text, alert details and the LLM note are shown with `textContent` only, never as HTML. A test checks that `app.js` has no `innerHTML`, `document.write` or `eval`.
- The Content-Security-Policy (`default-src 'self'`) allows only the gateway's own script file, no inline scripts. Alert links are shown only for `https://` URLs.
- The page has no login, like the rest of the local cluster.

Checked in headless Chrome against the production models and llm-guard services, with a local SQLite database: the Dutch sample gave a possible match 0.695 with an LLM note citing SR/03331/26; the confirmed match was stored; a listing with `<img onerror>` and `<script>` stayed plain text. The browser console had no CSP errors (only the favicon 404).

