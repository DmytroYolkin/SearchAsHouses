# register_bundle

Puts the matcher, the FAISS index, the hazard classifier and (since #70) the re-ranker with the evaluate report in one folder, and registers it as the model `searchashouses-bundle`. Every version is tagged, so it can be traced back to its data and code. deploy.yml (#58) ships a version only when its `deploy_flag` tag is `true`. Built in #29; the last step of the training pipeline (#30).

## How it works
- `build_tags`: all tags as text (Azure ML tags are strings). It refuses a missing piece:
  - `safetygate_alerts_version`, `abo_listings_version`: data asset versions
  - `git_commit`: commit of the code (train.yml passes `GITHUB_SHA`); must be a 7-40 character hex hash
  - `deploy_flag`, `verdict_threshold`: from evaluate's `deploy.json`; the gateway needs the threshold
  - headline metrics: `matcher_recall_at_10`, `matcher_precision`, `matcher_false_flags_per_1000`, `hazard_macro_f1`, `tfidf_macro_f1`
- `assemble`: copies `matcher/`, `index/`, `hazard/`, `metrics.json` and `deploy.json` into the output folder and writes `bundle.json` (model name, parts, tags).
- Re-ranker (#70): the optional input `reranker` (train_reranker output: `cross_encoder/`, `reranker_config.json`, `metrics.json`) is copied to `reranker/`, `bundle.json` lists `reranker` in `parts`, and `reranker_tags` adds the tags `reranker=true`, `reranker_recall_at_1` and `reranker_recall_at_10` (its test recall). Without it the bundle looks as before and the models service keeps the plain cosine order.
- `register` (only inside Azure ML):
  - uploads the folder as artifacts of the job's MLflow run
  - registers it with MLflow's classic registry calls (`create_registered_model`, `create_model_version`)
  - the train-cpu image has no Azure ML SDK, and MLflow 3's `register_model()` calls a "logged models" API that Azure ML answers with HTTP 404 (found in a spike in #29)
  - Azure ML shows the version with type `mlflow_model`; it is a plain folder

## Files
| File | What |
|---|---|
| `src/register_bundle.py` | `build_tags`, `assemble`, `register`, `main` |
| `component.yml` | inputs `matcher`, `index`, `hazard`, optional `reranker`, `report`, `git_commit`, `alerts_version`, `listings_version`; output `bundle` |
| `cluster_run.yml` | the evaluate chain of #28 + this step (earlier steps reused) |

## Commands
From `searchashouses/`:
```bash
python -m pytest tests/components/test_register_bundle.py
az ml job create -f azureml/components/register_bundle/cluster_run.yml --set inputs.git_commit=$(git rev-parse HEAD)   # ~$0.03
az ml model show -n searchashouses-bundle --version <v> --query tags
```
