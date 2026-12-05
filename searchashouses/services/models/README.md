# services/models

The models service (#38): a FastAPI app on port 8001 that loads a `searchashouses-bundle` folder and answers the gateway's two model questions. Only the gateway calls it. The Docker image is #39.

## Endpoints
| Endpoint | Body | Answer |
|---|---|---|
| `GET /health` | | `status`, `bundle_version`, `git_commit`, `alerts` (index size) |
| `POST /candidates` | `{"text": ..., "k": 20}` (k 1-50) | the k nearest alerts: `alert_id`, `category`, `risk_types`, `publication_date`, `score` (cosine) |
| `POST /hazards` | `{"text": ...}` | every risk type with `score`, its own `threshold` and `predicted` (score >= threshold), highest first |

Texts must be 1-5,000 characters (422 otherwise). The gateway decides what is flagged, using the bundle's verdict threshold.

## How it works
- `models_service/bundle.py`:
  - `Bundle` holds two functions, `encode` (matcher) and `hazard_probs` (hazard classifier), plus the FAISS index, the alert references, the labels and the thresholds
  - `from_folder()` loads a real bundle folder (matcher/, index/, hazard/, bundle.json)
  - the tests pass tiny fake functions instead, so they need no torch
- `models_service/main.py`: `create_app(bundle)`. Without a bundle it loads one at start-up from `BUNDLE_PATH`, with the registry version from `BUNDLE_VERSION`. The optional `INDEX_PATH` reads the FAISS index from another folder, such as the PersistentVolume in Kubernetes (#51).
- `requirements.txt`: the runtime packages, with the same model library versions as the train-cpu environment.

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
- `Dockerfile` builds the **base image**: python:3.11-slim, CPU torch, the code, no bundle (1.58 GB). CI builds it and pushes it to GHCR (`images.yml`).
- `Dockerfile.bundle` builds on a base image and only adds one registered bundle in `/bundle` (2.58 GB in total). deploy.yml (#58) will build it with the bundle version that has `deploy_flag=true`.
- `Dockerfile.bundle.dockerignore` sends only `bundle/` to that build. `.dockerignore` keeps `bundle/` out of the base build.

```bash
# from searchashouses/ (fetch_bundle.py needs an az login; it downloads about 1 GB into the git-ignored services/models/bundle/)
python services/models/fetch_bundle.py --version 2
docker build -t searchashouses-models-base:local services/models
docker build -f services/models/Dockerfile.bundle -t searchashouses-models:2 services/models
docker run --rm -p 8001:8001 searchashouses-models:2
curl localhost:8001/health      # {"status":"ok","bundle_version":"2",...}
```
- `fetch_bundle.py`: `ml_client.models.download`, then copies the folder that holds `bundle.json` to `bundle/` and writes `BUNDLE_VERSION.txt`.
- The image runs as the non-root user `app`, works offline (`HF_HUB_OFFLINE`), and reads `BUNDLE_VERSION` from the bundle at start.
- Start-up about 16 s; about 970 MB of memory.
