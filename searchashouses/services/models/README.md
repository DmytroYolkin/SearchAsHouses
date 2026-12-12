# services/models

The models service (#38): a FastAPI app on port 8001 that loads a `searchashouses-bundle` folder and answers the gateway's two model questions. Only the gateway calls it. The Docker image is #39.

## Endpoints
| Endpoint | Body | Answer |
|---|---|---|
| `GET /health` | | `status`, `bundle_version`, `git_commit`, `alerts` (index size) |
| `POST /candidates` | `{"text": ..., "k": 20}` (k 1-50) | `candidates`: the k best alerts (`alert_id`, `category`, `risk_types`, `publication_date`, alert details, `score` = cosine, `rerank_score` with a re-ranker); `top_score` (best cosine of the search: the gateway's verdict uses it); `reranked` (true/false) |
| `POST /hazards` | `{"text": ...}` | every risk type with `score`, its own `threshold` and `predicted` (score >= threshold), highest first |

Texts must be 1-5,000 characters (422 otherwise). The gateway decides what is flagged, using the bundle's verdict threshold.

## How it works
- `models_service/bundle.py`:
  - `Bundle` holds two functions, `encode` (matcher) and `hazard_probs` (hazard classifier), plus the FAISS index, the alert references, the labels and the thresholds
  - `from_folder()` loads a real bundle folder (matcher/, index/, hazard/, bundle.json)
  - the tests pass tiny fake functions instead, so they need no torch
- `models_service/main.py`: `create_app(bundle)`. Without a bundle it loads one at start-up from `BUNDLE_PATH`, with the registry version from `BUNDLE_VERSION`. The optional `INDEX_PATH` reads the FAISS index from another folder, such as the PersistentVolume in Kubernetes (#51).
- `requirements.txt`: the runtime packages, with the same model library versions as the train-cpu environment.

## Re-ranker (#70)
When the bundle has a `reranker/` folder (train_reranker output, added by register_bundle):
1. FAISS gives the top `max(k, RERANK_CANDIDATES)` alerts by matcher cosine. Default 10, not the 20 of training: measured on 2 torch threads (like the pod), 20 cross-encoder passes take p50 2.0 s / p95 2.2 s per listing, over the /screen target of 2 s; 10 take p50 1.0 s / p95 1.1 s. The gateway asks for 10 and shows 5, so re-ranking the top 10 changes what an officer sees; only recall@10 cannot grow (that needs depth 20).
2. `rerank()` scores each (listing, alert) pair with train_reranker's own `reranker_model.score`: cross-encoder on the listing + the alert text, barcode/brand/model match and the cosine, combined by the learned linear layer. The alert text and barcodes come from the index references (build_index since #70); the service never returns those two fields.
3. The alerts come back sorted by `rerank_score`, cut to k; every alert keeps its cosine `score`.
4. `top_score` stays the best cosine of the search, because evaluate calibrated the verdict threshold on the cosine; the re-ranker score has another scale. So the re-ranker changes the order (and the alerts the note cites), never the verdict.

Fallbacks: a bundle without `reranker/` or an index without alert texts (bundles before #70) keeps the plain cosine order (`reranked: false`). `RERANK_CANDIDATES` (env) sets the depth; `0` turns the re-ranker off without a new image. `/model-info` shows `reranker` (`model` = base model@revision, `candidates` = depth, `trained_on_top`, `weights`) or `null`.

Measured locally (#70, bundle 7's matcher/hazard/index + the re-ranker of run bubbly_puppy_n83jt1zxjb, 2 torch threads, gateway in-process, no note, 114 requests): /screen p50 1.01 s, p95 1.26 s (matcher only: p50 0.10 s, p95 0.11 s). The Dutch sample keeps SR/03331/26 at rank 1 and its verdict (cosine 0.695). Process memory +0.8 GB on Windows, so the models pod's memory limit went from 2.5 Gi to 3 Gi.
The image copies `reranker_model.py` and `reranker_features.py` of `azureml/components/train_reranker/src/` into `/app/components/`; the cross-encoder weights come from the bundle, so it still runs offline.

## Run locally
From `searchashouses/services/models/`, with the packages of `requirements.txt` and a bundle folder (for example from `az ml model download -n searchashouses-bundle --version 2`):
```bash
BUNDLE_PATH=<bundle folder> BUNDLE_VERSION=2 uvicorn models_service.main:app --port 8001
curl localhost:8001/health
curl -X POST localhost:8001/candidates -H "Content-Type: application/json" -d '{"text": "Kinder regenjas blauw", "k": 3}'
```
Tests (from the repo root): `pytest searchashouses/tests/services/test_models.py`

## Docker images (#39, #48)
Two Dockerfiles, so the 1 GB bundle never goes to GHCR with the code:
- `Dockerfile` builds the **base image**: python:3.11-slim, CPU torch, the code, no bundle (1.58 GB). CI builds it and pushes it to GHCR (`images.yml`). Its context is `searchashouses/` (#66): it also copies `validate_alerts.py`, `build_pairs.py` and `build_index.py` into `/app/components/` for the index refresh, and `reranker_model.py` + `reranker_features.py` for the re-ranker (#70).
- `Dockerfile.bundle` builds on a base image and only adds one registered bundle in `/bundle` (2.58 GB in total). deploy.yml (#58) will build it with the bundle version that has `deploy_flag=true`.
- `Dockerfile.bundle.dockerignore` sends only `bundle/` to that build. `Dockerfile.dockerignore` sends only the service code and those five files to the base build.

```bash
# from searchashouses/ (fetch_bundle.py needs an az login; it downloads about 1 GB into the git-ignored services/models/bundle/)
python services/models/fetch_bundle.py --version 2
docker build -f services/models/Dockerfile -t searchashouses-models-base:local .
docker build -f services/models/Dockerfile.bundle -t searchashouses-models:2 services/models
docker run --rm -p 8001:8001 searchashouses-models:2
curl localhost:8001/health      # {"status":"ok","bundle_version":"2",...}
```
- `fetch_bundle.py`: `ml_client.models.download`, then copies the folder that holds `bundle.json` to `bundle/` and writes `BUNDLE_VERSION.txt`.
- `publish_hf.py` (#75): copies the bundle's matcher (a SentenceTransformer folder) to the git-ignored `hf_matcher/`, writes the model card (README.md: intended use and limits, training, test metrics from the bundle's metrics.json, Safety Gate credit and ABO CC BY 4.0) and uploads it to `<hf-user>/searchashouses-matcher` with `HF_TOKEN` from `.env` (`--dry-run` writes the folder only). Run from `searchashouses/` after `fetch_bundle.py`.
- The image runs as the non-root user `app`, works offline (`HF_HUB_OFFLINE`), and reads `BUNDLE_VERSION` from the bundle at start.
- Start-up about 16 s; about 970 MB of memory.

## Weekly index refresh (#66)
`models_service/refresh.py` runs in the CronJob `refresh-index` (k8s/base/refresh-index.yaml), Friday 20:00 UTC, two hours after ingest.yml (#65):
1. reads `alerts.jsonl` of the newest pull folder `safetygate/<date>/` in the `alerts` container with a read-only SAS token (Secret `alerts-reader`);
2. cleans the whole snapshot with `validate_alerts.clean_alerts`, builds the alert text with `build_pairs.alert_text` and the references with `build_index.make_references`, so new alerts look exactly like the ones from training;
3. encodes only the alerts that are not in the index yet, with the matcher of the bundle in the image, and appends them;
4. writes `alerts.jsonl`, then `alerts.faiss`, then `index_info.json` (each to a .tmp file + rename) and calls `POST /reload-index`.

It refuses to touch an index that belongs to another bundle (`BUNDLE_VERSION.txt` on the volume differs). `/model-info` shows `index: {alerts, refreshed_at, source, added}`.
Tests: `pytest searchashouses/tests/services/test_refresh_index.py`
