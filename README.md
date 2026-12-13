<div align="center">

# SearchAsHouses

**Multilingual product-safety screening for online marketplaces.**<br>
Finds the EU Safety Gate alert a marketplace listing resembles, in Dutch, French or English, and hands it to a human compliance officer with the likely hazard and a guarded review note.

[![CI](https://github.com/DmytroYolkin/SearchAsHouses/actions/workflows/ci.yml/badge.svg)](https://github.com/DmytroYolkin/SearchAsHouses/actions/workflows/ci.yml)
[![Images](https://github.com/DmytroYolkin/SearchAsHouses/actions/workflows/images.yml/badge.svg)](https://github.com/DmytroYolkin/SearchAsHouses/actions/workflows/images.yml)
[![Website](https://github.com/DmytroYolkin/SearchAsHouses/actions/workflows/pages.yml/badge.svg)](https://dmytroyolkin.github.io/SearchAsHouses/)
![Python](https://img.shields.io/badge/python-3.11-1f3a5f)
![Azure ML](https://img.shields.io/badge/Azure%20ML-pipelines%20%C2%B7%20sweep%20%C2%B7%20registry-1f3a5f)
![MLflow](https://img.shields.io/badge/MLflow-tracking-1f3a5f)
![Kubernetes](https://img.shields.io/badge/Kubernetes-k3d-1f3a5f)
![FastAPI](https://img.shields.io/badge/FastAPI-gateway-1f3a5f)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-searchashouses--matcher-a4462a)](https://huggingface.co/dmytroyolkin/searchashouses-matcher)

[**Website and dashboards**](https://dmytroyolkin.github.io/SearchAsHouses/) ·
[**Guided tour**](https://dmytroyolkin.github.io/SearchAsHouses/#tour) ·
[**Model card**](https://huggingface.co/dmytroyolkin/searchashouses-matcher) ·
[**Quick start**](#quick-start)

<img src="searchashouses/site/img/81-officer-page-screened.jpg" alt="Officer review page: listing, matched Safety Gate alerts and the review note" width="880">

<sub>The officer page: a Dutch listing, the matched alerts (the cited one highlighted) and the review note. The officer decides.</sub>

</div>

---

## Why

Every week the European Commission publishes about a hundred dangerous non-food products in **Safety Gate**: toys with loose small parts, chargers that overheat, cosmetics with banned chemicals. Online marketplaces should keep them off their platforms, but a recalled product rarely comes back under the words of the alert:

> Seller, in Dutch: *"Houten xylofoon voor peuters met stokje"*<br>
> Alert SR/03331/26, in English: *"Musical toy – Xylophone, Flying Tiger Copenhagen, 3033045"*

Keyword search misses this, and no person can read every listing against 12,000+ alerts. **SearchAsHouses** reads each listing of *BelBazaar* (a fictional Belgian marketplace) and returns:

1. the alerts it most resembles, across languages, re-ranked by a cross-encoder;
2. the likely hazard among 16 risk types;
3. a short review note from gpt-4.1-mini that has passed **eight guardrails** and cites only alerts that were really found.

It **never** decides that a product is dangerous, never removes a listing and never gives a legal conclusion. A person decides, and that decision flows back into the next evaluation.

## Results

Measured on alerts the models never saw (the newest 30 days: 295 alerts as 933 EN/NL/FR listings) plus 2,000 normal listings, and on 50 listings written by hand.

| | Target | Result |
|---|---|---|
| Right alert in the top 10 (translated NL / FR) | ≥ 80 % | **87.7 % / 85.4 %** |
| Right alert in the top 10 (hand-written listings) | ≥ 60 % | **50 of 50** |
| Right alert at rank 1 after re-ranking | – | **87 %** (79 % before) |
| Flags that show their right alert | ≥ 70 % | **88.9 %** |
| False flags per 1,000 normal listings | ≤ 20 | **1.0** |
| Gap between languages | ≤ 10 points | **5.1 points** |
| Hazard classifier vs TF-IDF baseline (listing views) | + 5 points | **+7.4** (bundle 7), +5.2 (bundle 11) |
| Guardrail attack set caught / invented references | 100 % / 0 | **33 of 33 / 0** |
| `/screen` latency p95, without the note | < 2 s | **0.79 s** |
| Azure cost of the whole project | $90 credit | **EUR 8.07** |

Honest notes: the verdict threshold is calibrated on the test set, so precision is slightly optimistic (the hand-written set is the independent check: 38 of 50 flagged). The hazard target was first set on English alert texts, where the model only ties TF-IDF (+0.2); [research](searchashouses/notebooks/) showed that the gain is on the Dutch and French listings that `/screen` actually receives.

## Architecture

```mermaid
flowchart LR
  SG["Safety Gate<br/>weekly XML"]
  BB["BelBazaar backend"]

  subgraph GH["GitHub Actions"]
    ING["ingest.yml · Fridays"]
    TR["train.yml"]
    DEP["deploy.yml<br/>staging → approval → production"]
    MON["monitor.yml · Mondays"]
  end

  subgraph AZ["Azure Machine Learning"]
    DA[("Data assets<br/>alerts v1–v3 · listings · feedback")]
    PIPE["train_pipeline<br/>validate → translate → pairs →<br/>hazard sweep + matcher → index →<br/>re-ranker → evaluate → register"]
    MLF["MLflow<br/>metrics"]
    REG[("Model registry<br/>searchashouses-bundle")]
  end

  subgraph K8S["Kubernetes · k3d"]
    GW["gateway<br/>FastAPI"]
    MOD["models<br/>matcher · hazard · re-ranker"]
    LLM["llm-guard<br/>8 guardrails"]
    PG[("postgres<br/>StatefulSet")]
    IDX[("FAISS index<br/>PersistentVolume")]
    CRON["refresh-index<br/>CronJob"]
  end

  AOAI["Azure OpenAI<br/>gpt-4.1-mini"]

  SG --> ING --> DA
  TR --> PIPE
  DA --> PIPE --> REG
  PIPE -.-> MLF
  REG --> DEP --> MOD
  BB --> GW
  GW --> MOD
  GW --> LLM --> AOAI
  GW --> PG --> MON
  MOD --- IDX
  DA --> CRON --> IDX
```

Three processes share one set of models:

| Process | Runs on | Started by | Result |
|---|---|---|---|
| **Training** | Azure ML CPU cluster that scales to 0 | `train.yml` on a code change, or the monthly schedule | a tested, tagged model bundle |
| **Serving** | local Kubernetes (k3d): staging + production | `deploy.yml`, after a human approval | `/screen`, `/feedback`, `/officer` |
| **Weekly refresh** | GitHub Actions + a CronJob | timer, every Friday | new alerts in the index, no retraining |

Why Azure ML and not Kubeflow: Kubeflow Pipelines would chain the same containerised steps on Kubernetes, but it needs a cluster that runs all the time. Azure ML's compute scales to zero, so training costs only while it runs, and the local cluster stays free for serving.

## Try the API

```bash
curl -X POST http://localhost:8080/screen -H "Content-Type: application/json" -d '{
  "listing_id": "BB-1001", "language": "nl", "brand": "Flying Tiger",
  "title": "Houten xylofoon voor peuters met stokje",
  "description": "Xylofoon met 8 gekleurde metalen toetsen op een houten frame ...",
  "include_note": true }'
```

```jsonc
{
  "verdict": "possible_match",            // top similarity 0.695 >= calibrated threshold 0.576
  "candidates": [{ "alert_id": "SR/03331/26", "score": 0.6951, "risk_types": ["Choking"],
                   "brand": "Flying Tiger Copenhagen", "name": "Xylophone", "model": "3033045" }],
  "hazards": [{ "risk_type": "Choking", "score": 0.8388 }],
  "note": { "summary": "Possible match: The wooden xylophone listing resembles an alert ...",
            "cited_alerts": ["SR/03331/26"], "suggested_action": "review" },
  "note_source": "llm",
  "versions": { "bundle": "11", "reranker": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1@1427fd6" }
}
```

| Endpoint | Purpose |
|---|---|
| `POST /screen` | verdict, top 5 alerts with links, risk types, guarded note, screening id, bundle version |
| `POST /feedback` | the officer's decision → postgres → `officer_feedback` data asset → next evaluation |
| `GET /health` · `GET /model-info` | probes; running bundle, index size, re-ranker, guardrail counts |
| `GET /officer` · `GET /docs` | review page for the officer · OpenAPI contract |

## MLOps in this repository

| Practice | How it is done |
|---|---|
| **Reproducible pipelines** | 10 Azure ML components (CLI v2 YAML + `src/`), registered with the git commit as version; unchanged steps are reused from cache |
| **Experiment tracking** | MLflow: parameters, loss per epoch, 100+ evaluation metrics per run, with bootstrap confidence intervals against baselines |
| **Hyperparameter tuning** | sweep job (4 trials, bandit early stopping) on validation listing views |
| **Data versioning** | data assets for alerts (v1–v3), listings, photos, hand-written tests and officer feedback |
| **Model lineage** | each bundle is tagged with its data versions, git commit and metrics; `stage=production` marks what runs |
| **Deployment gate** | `evaluate` re-scores production on the new test set; deploy only with higher recall and no lower precision; staging → smoke test → required reviewer → production |
| **CI** | ruff + 355 tests on every PR, including a 33-attack guardrail set; every component must have a test |
| **Serving** | FastAPI services with probes, limits, ConfigMap/Secrets, index on a volume, postgres StatefulSet, kustomize overlays |
| **Monitoring** | weekly drift and guardrail-rate check that opens an issue; guardrail events in `/model-info` |
| **Security** | OIDC to Azure (no stored secret), secrets only in `.env` / GitHub / Kubernetes Secrets, self-hosted runner never runs PR jobs |
| **Responsible AI** | Azure ML RAI dashboard + own scorecard, fairness per language and country, human decision by design |
| **Cost control** | cluster 0–1 nodes, idle check script, local Kubernetes instead of managed endpoints: EUR 8.07 in total |

## Workflows

| Workflow | Trigger | What it does |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | pull request, push to main | ruff + pytest (required checks) |
| [`images.yml`](.github/workflows/images.yml) | service code changed | builds gateway, models, llm-guard; pushes to GHCR from main |
| [`ingest.yml`](.github/workflows/ingest.yml) | Fridays 18:00 UTC | new Safety Gate alerts → next data asset version |
| [`train.yml`](.github/workflows/train.yml) | pipeline code changed, manual | registers components, runs the pipeline (up to 6 h), writes metrics to the run summary, starts the deploy if the gate allows |
| [`deploy.yml`](.github/workflows/deploy.yml) | from train.yml, manual | bundle image → staging → approval → production → registry tag → GHCR |
| [`monitor.yml`](.github/workflows/monitor.yml) | Mondays 07:00 UTC | drift + guardrail rate; opens an issue on an alarm |
| [`export-feedback.yml`](.github/workflows/export-feedback.yml) | manual | officer decisions → `officer_feedback` data asset |
| [`pages.yml`](.github/workflows/pages.yml) | site changed | publishes the [project website](https://dmytroyolkin.github.io/SearchAsHouses/) |

## Quick start

Tests need no Azure and no cluster (Python 3.11):

```bash
git clone https://github.com/DmytroYolkin/SearchAsHouses.git
cd SearchAsHouses
python -m venv .venv
.venv/Scripts/activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt -r searchashouses/azureml/setup/requirements.txt
ruff check .
pytest                          # tests that need torch or Azure OpenAI are skipped
```

The full system needs your own Azure resources and a local cluster:

1. Copy `.env.example` to `.env` and fill in the values (never commit `.env`).
2. Azure ML: [setup](searchashouses/azureml/setup/README.md) (workspace, cluster, datastores) → [ingest](searchashouses/ingest/README.md) (data assets) → [pipelines](searchashouses/azureml/pipelines/README.md) (training).
3. Cluster: `k3d cluster create --config searchashouses/k8s/k3d-cluster.yaml`, secrets with `searchashouses/k8s/create_secret.sh`, deploy with `searchashouses/k8s/deploy.ps1` ([k8s README](searchashouses/k8s/README.md)).
4. Try it: `python searchashouses/tests/client/belbazaar_client.py`, or open http://localhost:8080/officer.

## Repository layout

```
.github/workflows/        ci · images · ingest · train · deploy · monitor · export-feedback · pages
searchashouses/
├── ingest/               Safety Gate + ABO download, data asset registration, feedback export
├── azureml/
│   ├── setup/            workspace, cluster, datastores, idle check (SDK v2)
│   ├── environments/     train-cpu · translate-cpu · embed-cpu
│   ├── components/       validate_alerts · translate_nl_fr · build_pairs · train_hazard · train_matcher
│   │                     build_index · train_reranker · evaluate · register_bundle · embed_images
│   ├── pipelines/        train_pipeline.yml · rai_pipeline.yml
│   └── schedules/        monthly_retrain.yml
├── services/
│   ├── gateway/          FastAPI: /screen · /feedback · /officer · /health · /model-info
│   ├── models/           matcher · hazard classifier · re-ranker · FAISS index · refresh job
│   └── llm_guard/        prompt · guardrails G1–G8 · template fallback
├── k8s/                  base manifests · staging/production overlays · deploy.ps1
├── tests/                unit · API · guardrail attack set · workflow and manifest tests
├── notebooks/            data exploration · hazard research
├── data/samples/         small samples · 50 hand-written NL/FR test listings
└── site/                 project website (GitHub Pages)
```

Each folder has its own README with the command to run it ([overview](searchashouses/README.md)).

## Responsible AI

- **Human in control:** answers say *possible match* or *no match*; the only suggested action is *review*; nothing is removed automatically.
- **Guardrails G1–G8:** input cleaning and PII removal, injection detection (EN/NL/FR rules + DeBERTa), data fencing, strict output schema, citation check, wording check (no legal or certain claims), template fallback, event logging.
- **Fairness:** recall and flag rate per language and per country of origin; RAI error analysis on the hazard classifier.
- **Privacy:** contact details are removed before the language model; the database stores no listing or note text.
- **Limits:** one test period of 295 alerts; Dutch and French training texts are machine translations; photos are not compared yet; serving runs on one laptop.

## Data credits

**Safety Gate:** Contains product safety alert data from Safety Gate, the EU rapid alert system for dangerous non-food products (European Commission, https://ec.europa.eu/safety-gate-alerts/), © European Union, 1995-2026. The weekly report data is published under CC0 1.0 (data.europa.eu dataset rapex-rapid-alert-system-non-food); this project parsed, cleaned and translated it. Product photos and brand names belong to their rightholders. SearchAsHouses is not affiliated with or endorsed by the European Commission.

**Amazon Berkeley Objects (ABO):** Product listings and images from the Amazon Berkeley Objects dataset (https://amazon-berkeley-objects.s3.amazonaws.com/index.html), licensed under CC BY 4.0. Credit for the data, including all images: Amazon.com. Credit for building the dataset: Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Arnab Dhua, Xi (Brian) Zhang, Tomas Yago-Vicente (Amazon.com), Jasmine Collins, Shubham Goel, Jitendra Malik (UC Berkeley); J. Collins et al., "ABO: Dataset and Benchmarks for Real-World 3D Object Understanding", CVPR 2022. This project parsed, filtered and translated the listings.

<div align="center"><sub>Howest MCT · MLOps home project · Dmytro Yolkin · BelBazaar is fictional</sub></div>
