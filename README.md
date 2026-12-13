# SearchAsHouses

SearchAsHouses screens product listings of BelBazaar (a fictional Belgian online marketplace; listings in Dutch, French and English) against EU Safety Gate alerts on dangerous non-food products. It flags listings that look like a product from a known alert, so a human compliance officer can review them. It never decides that a product is dangerous, never removes a listing and never gives a legal conclusion.

This is an MLOps home project: training runs in Azure Machine Learning, serving runs on a local Kubernetes cluster, and GitHub Actions connects the two.

## Architecture
Three processes (details in `CLAUDE.md` and the report):

```
1. Training (Azure ML, train.yml / monthly schedule)
   Safety Gate alerts + ABO listings (data assets)
     -> validate_alerts -> translate_nl_fr (parallel job) -> build_pairs
     -> train_hazard (sweep) + train_matcher -> build_index -> train_reranker
     -> evaluate (deploy flag) -> register_bundle (searchashouses-bundle + tags)

2. Inference (local k3d Kubernetes cluster, deploy.yml: staging -> approved production)
   BelBazaar backend -> gateway /screen, /feedback, /health, /model-info, /officer
     -> models (matcher + FAISS index on a volume, re-ranker, hazard classifier)
     -> llm-guard (review note behind guardrails G1-G8, Azure OpenAI gpt-4.1-mini)
     -> postgres (screenings, officer decisions)

3. Weekly refresh: ingest.yml (Fridays) registers new alerts -> refresh-index CronJob
   adds them to the index with the same matcher (no retraining)
```

Feedback loop: officer decisions (`/feedback`) are exported as the `officer_feedback` data asset and scored by evaluate in the next training run.

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | pull request, push to main | ruff + pytest (required checks) |
| `images.yml` | PR (build), push to main (push to GHCR) | gateway, models, llm-guard images |
| `train.yml` | push to main on `azureml/**`, manual | registers components, runs `train_pipeline.yml`, metrics in the run summary, starts deploy.yml if the deploy flag is true |
| `deploy.yml` | manual or from train.yml | bundle image -> staging -> approval -> production (self-hosted runner on the laptop) |
| `ingest.yml` | Fridays | new Safety Gate alerts -> next data asset version |
| `monitor.yml` | Mondays | drift + guardrail rate, opens an issue on an alarm |
| `export-feedback.yml` | manual | officer decisions -> `officer_feedback` data asset |

The matcher is also on the HuggingFace Hub: [dmytroyolkin/searchashouses-matcher](https://huggingface.co/dmytroyolkin/searchashouses-matcher).

## Quick start
Tests (no Azure, no cluster; Python 3.11):
```bash
git clone https://github.com/DmytroYolkin/SearchAsHouses.git
cd SearchAsHouses
python -m venv .venv
.venv/Scripts/activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt -r searchashouses/azureml/setup/requirements.txt
ruff check .
pytest                          # tests that need torch or Azure OpenAI are skipped
```

Azure and the cluster (needs your own resources):
1. Copy `.env.example` to `.env` and fill in the values (never commit `.env`).
2. Azure ML: `searchashouses/azureml/setup/README.md` (workspace, cluster, datastores), then `searchashouses/ingest/README.md` (data assets) and `searchashouses/azureml/pipelines/README.md` (training).
3. Cluster: `k3d cluster create --config searchashouses/k8s/k3d-cluster.yaml`, secrets with `searchashouses/k8s/create_secret.sh`, deploy with `searchashouses/k8s/deploy.ps1` (see `searchashouses/k8s/README.md`).
4. Try it: `python searchashouses/tests/client/belbazaar_client.py` or open http://localhost:8080/officer.

## Layout
| Path | What it holds |
|---|---|
| `searchashouses/` | all project code (see `searchashouses/README.md`) |
| `.github/` | GitHub Actions workflows, helper scripts, issue and PR templates |
| `.claude/` | living project state (`context.md`) and working rules |
| `CLAUDE.md` | stable project context: goals, constraints, targets |
| `pyproject.toml` | ruff and pytest settings |
| `requirements-dev.txt` | lint and test tools for CI |
| `.env.example` | names of the secrets the project needs (no values) |

## Data credits
**Safety Gate:** Contains product safety alert data from Safety Gate, the EU rapid alert system for dangerous non-food products (European Commission, https://ec.europa.eu/safety-gate-alerts/), © European Union, 1995-2026. The weekly report data is published under CC0 1.0 (data.europa.eu dataset rapex-rapid-alert-system-non-food); this project parsed, cleaned and translated it. Product photos and brand names belong to their rightholders. SearchAsHouses is not affiliated with or endorsed by the European Commission.

**Amazon Berkeley Objects (ABO):** Product listings and images from the Amazon Berkeley Objects dataset (https://amazon-berkeley-objects.s3.amazonaws.com/index.html), licensed under CC BY 4.0. Credit for the data, including all images: Amazon.com. Credit for building the dataset: Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Arnab Dhua, Xi (Brian) Zhang, Tomas Yago-Vicente (Amazon.com), Jasmine Collins, Shubham Goel, Jitendra Malik (UC Berkeley); J. Collins et al., "ABO: Dataset and Benchmarks for Real-World 3D Object Understanding", CVPR 2022. This project parsed, filtered and translated the listings.
