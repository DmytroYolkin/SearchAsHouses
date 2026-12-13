# searchashouses

All project code. Commands run from this folder unless a README says otherwise.

| Folder | What it does | Run (from `searchashouses/`) |
|---|---|---|
| `azureml/setup/` | create workspace, CPU cluster, datastores, Azure OpenAI resource; check for idle resources | `python azureml/setup/workspace.py`, `compute.py`, `datastores.py`; after every Azure session `python azureml/setup/check_idle.py` |
| `azureml/environments/` | training environments `train-cpu`, `translate-cpu`, `embed-cpu` (conda + Azure ML base image) | `az ml environment create -f azureml/environments/train-cpu.yml` |
| `azureml/components/` | one Azure ML component per pipeline step (`component.yml` + `src/`): validate_alerts, translate_nl_fr, build_pairs, embed_images, train_hazard, train_matcher, build_index, train_reranker, evaluate, register_bundle | each folder's README (local run of `src/*.py`, `cluster_run.yml`) |
| `azureml/pipelines/` | `train_pipeline.yml` (training, hazard sweep) and `rai_pipeline.yml` (Responsible AI dashboard + scorecard) | `az ml job create -f azureml/pipelines/train_pipeline.yml --set inputs.git_commit=$(git rev-parse HEAD)` (train.yml does this) |
| `azureml/schedules/` | monthly retrain schedule | `bash azureml/schedules/create_schedule.sh` |
| `ingest/` | pull Safety Gate alerts and ABO listings, export officer decisions, register data assets | `python ingest/safetygate.py --since 2024-01-01`, `python ingest/register.py` (alerts; `abo_listings`, `officer_feedback`, `handwritten_test` as argument) |
| `services/gateway/` | FastAPI gateway: /screen, /feedback, /health, /model-info, /officer page | `uvicorn gateway.main:app --port 8000` (in the folder) or the Docker image |
| `services/models/` | models service (matcher + FAISS, re-ranker, hazard), bundle download, HuggingFace publish | `python services/models/fetch_bundle.py --version <v>`; `docker build -f services/models/Dockerfile.bundle ...` (deploy.ps1) |
| `services/llm_guard/` | review note: prompt, guardrails G1-G7, fallback | `uvicorn llm_guard.main:app --port 8002` (in the folder) |
| `k8s/` | k3d cluster config, `base/` manifests, `overlays/` staging + production, deploy, secrets, runner, weekly monitor | `k3d cluster create --config k8s/k3d-cluster.yaml`; `powershell -File k8s/deploy.ps1 -BundleVersion <v> -Overlay staging` |
| `tests/` | unit, component, guardrail (attack set), API, workflow and manifest tests; BelBazaar client + latency script | `pytest` (from the repo root); `python tests/client/belbazaar_client.py` |
| `notebooks/` | data exploration (01) and hazard research (02) | `jupyter nbconvert --to notebook --execute notebooks/<name>.ipynb` |
| `data/samples/` | small samples only: Safety Gate XML, ABO listings, BelBazaar listings, hand-written NL/FR test listings | used by tests and the client |
| `report/` | git-ignored: report draft, worklog, screenshots | none |

Every folder has its own README with the details.

## Data credits
**Safety Gate:** Contains product safety alert data from Safety Gate, the EU rapid alert system for dangerous non-food products (European Commission, https://ec.europa.eu/safety-gate-alerts/), © European Union, 1995-2026. The weekly report data is published under CC0 1.0 (data.europa.eu dataset rapex-rapid-alert-system-non-food); this project parsed, cleaned and translated it. Product photos and brand names belong to their rightholders. SearchAsHouses is not affiliated with or endorsed by the European Commission.

**Amazon Berkeley Objects (ABO):** Product listings and images from the Amazon Berkeley Objects dataset (https://amazon-berkeley-objects.s3.amazonaws.com/index.html), licensed under CC BY 4.0. Credit for the data, including all images: Amazon.com. Credit for building the dataset: Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Arnab Dhua, Xi (Brian) Zhang, Tomas Yago-Vicente (Amazon.com), Jasmine Collins, Shubham Goel, Jitendra Malik (UC Berkeley); J. Collins et al., "ABO: Dataset and Benchmarks for Real-World 3D Object Understanding", CVPR 2022. This project parsed, filtered and translated the listings.

Samples in `data/samples/`:
- `safetygate_sample.xml`: the first 5 of 104 alerts of Safety Gate weekly report 2026-46, otherwise unchanged
- `safetygate_weekly_list_sample.xml`: the first 3 entries of the weekly report list
- `abo_sample.json`: 5 unchanged ABO listings (Dutch, English + Hindi, German, one without bullet points, US English)
