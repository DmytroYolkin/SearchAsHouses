# train_hazard

Trains the multilingual multi-label hazard classifier: it reads a product text and gives a probability for every risk type (Chemical, Choking, Electric shock, ...), with one decision threshold per risk type. Built in #24 (code), #25 (component.yml, MLflow, cluster run); in the training pipeline it runs as a sweep (#71, see `azureml/pipelines/README.md`).

## How it works
- **Input:** the `documents` output of build_pairs (`alerts.jsonl`). Only `split == "train"` alerts are used, so the test alerts stay unseen for evaluate (#27). 15% of them (random, seed 42) form a validation part.
- **Labels:** the cleaned risk types of validate_alerts. A risk type with fewer than 50 training alerts (Asphyxiation, Explosion, Security, ...) goes into Safety Gate's own catch-all label `Health risk / other`. An alert can have several labels (multi-label).
- **Model:**
  - encoder `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (50+ languages incl. Dutch and French, Apache 2.0, revision pinned)
  - mean of the token vectors
  - one linear layer with one output per label (sigmoid)
  - only the top 4 of the 12 encoder layers and the head learn, so CPU training stays short (2 layers: validation macro-F1 0.587; 4 layers: 0.654)
- **Class weights:** `pos_weight = sqrt(negatives / positives)`, capped at 30, so rare risk types are not ignored.
- **Thresholds:** for every label, the threshold (0.05 to 0.95) with the best F1 on the validation part. With fewer than 5 validation positives it stays 0.5.
- **Why a random validation split:** a time-based one (newest 15%) was tried in #25: it held back exactly the alerts closest to the test period and left too few rare positives, and test macro-F1 dropped (0.553 -> 0.470).
- **MLflow (in Azure ML):** the settings as parameters, `train_loss` and `val_macro_f1` per epoch (validation thresholds tuned after every epoch, so the sweep can stop weak trials early, #71), and with the optional input `pairs` (build_pairs train output) `val_views_macro_f1` per epoch: the saved thresholds on up to 2,000 listing views (EN/NL/FR anchors) of the validation alerts, the metric the sweep ranks on (#209), `val_macro_f1_at_0_5`, `f1_<label>` and `threshold_<label>` as metrics, and `hazard_config.json` as a file.

## Files
| File | What |
|---|---|
| `src/hazard_labels.py` | Labels, class weights, threshold choice, F1 (standard library only, tested in CI) |
| `src/train_hazard.py` | Model, training loop, saving, MLflow logging (needs torch + transformers: environment `train-cpu`) |
| `component.yml` | Azure ML component: input `documents`, settings `epochs`, `unfreeze_layers`, `lr`, `val_share`, `seed`; output `model` |
| `cluster_run.yml` | Pipeline job for a cluster run: validate_alerts:1 -> build_pairs:1 -> train_hazard (4 h timeout) |
| `src/hazard_rai.py` | One risk type of the classifier as an MLflow sklearn-flavour model + the RAI train/test tables (#73) + our own scorecard (`scorecard` command, #74, see `azureml/pipelines/README.md`) |
| `rai_check.yml` | Pipeline job: RAI tables -> the registry's RAI constructor on the registered `hazard-rai` model (#73) |

## Output folder
| Path | Content |
|---|---|
| `encoder/` | fine-tuned encoder + tokenizer (`save_pretrained`) |
| `head.pt` | weights of the linear head |
| `hazard_config.json` | base model + revision, max_length, labels, risk type -> label map, threshold per label |
| `metrics.json` | validation macro-F1 (tuned thresholds and at 0.5), F1 per label, sizes, training time |

## Run locally
From `searchashouses/`, with torch and transformers installed (same versions as `azureml/environments/train-cpu.conda.yml`):
```bash
python azureml/components/train_hazard/src/train_hazard.py --documents <build_pairs documents folder> --output <folder> --max-train 1000 --epochs 1   # quick check
python -m pytest tests/components/test_train_hazard.py
```
Cluster run and registration (Azure, costs credit: cpu-cluster about 35 min, ~$0.12; measured in #25):
```bash
az ml job create -f azureml/components/train_hazard/cluster_run.yml
az ml component create -f azureml/components/train_hazard/component.yml
```

## Responsible AI format (#73)
The Azure ML RAI dashboard (#74) needs the classifier in a form its components can load.
- **Text component gone:** Microsoft removed `rai_text_insights` (the RAI text dashboard) from the `azureml` registry in August 2025 (azureml-assets PR #4376); `az ml component show --registry-name azureml --name rai_text_insights` answers "Could not find component". Only the tabular components are left (constructor, error analysis, explanation, counterfactual, causal, gather, scorecard; version 0.22.0, environment `responsibleai-tabular` 28: responsibleai 0.36, Python 3.10 in the image).
- **What the tabular components accept:** a binary or multiclass classifier saved as an MLflow model in the **sklearn flavour** (the constructor unwraps it and calls `predict()` / `predict_proba()`), and train/test tables (MLTable or Parquet) whose string columns are all declared categorical.
- **How the hazard classifier fits:** `src/hazard_rai.py` shows the multi-label classifier one risk type at a time (default `Chemical`: 120 of the 295 test alerts).
  - `HazardLabelModel.predict_proba(table)` runs the classifier on the `text` column and returns `[P(no label), P(label)]`
  - `predict()` applies the label's own threshold from `hazard_config.json` (Chemical 0.55), as the models service does
  - the other columns (`language`, `view`, `category`, `origin`, `words`) are cohorts for the error analysis; the model ignores them
  - the model files (encoder, head, config) are inside the pickled object as bytes, so the MLflow folder is self-contained (~490 MB); they are loaded with torch on the first prediction, and predictions are cached per text
  - saved with plain `pickle`, the class taken from the module `hazard_rai` (shipped in the model's `code/` folder): a first try from the script itself pickled the class of `__main__` by value with cloudpickle, and another cloudpickle version could not read it (`Can't get attribute '_class_setstate'`)
  - the MLflow `conda.yaml` lists only what the RAI environment lacks: CPU torch 2.14.1 (extra index download.pytorch.org/whl/cpu) and transformers 5.20.2; the components install it with `use_model_dependency: true`. These are older than train-cpu's (2.15.0 / 5.24.1) because the registry's `responsibleai-tabular` environment runs **Python 3.10** (its spec on GitHub says 3.11), and the newer versions need 3.11 (the first Azure run failed with `No matching distribution found for torch==2.15.0+cpu`). Checked locally: same predictions with both version pairs
- **Tables** (`hazard_rai.py data`): test = every listing view of the test alerts (EN, NL, FR title and description, 933 rows: the texts the models service gets); train = 50 random training alerts (English alert text, view `alert`; the dashboard only uses the train table for data balance, which compares every pair of text values, so 1,000 rows made error analysis run over 1 h, #74); `target` = 1 when the alert's risk types map to the label (same map as train_hazard). Category and origin country with fewer than 10 test alerts become `Other` / `other`; no country = `unknown`.

Save and register (free: storage only), from `searchashouses/`, with mlflow, torch and transformers installed:
```bash
python azureml/components/train_hazard/src/hazard_rai.py model --hazard services/models/bundle/hazard --label Chemical --output <folder>
az ml model create --name hazard-rai --type mlflow_model --path <folder> --tags bundle_version=7 label=Chemical
```
Registered versions: `hazard-rai:1` (torch 2.15.0 pins, refused by the Python 3.10 RAI environment) and `hazard-rai:2` (same `model.pkl`, copied inside the storage account; new conda.yaml), used by `rai_check.yml` and `rai_pipeline.yml`. The upload of the ~490 MB folder took 23 min on the laptop's Wi-Fi.

Check that the RAI constructor accepts it (Azure, costs credit: cpu-cluster about 20 min, ~$0.07):
```bash
az ml job create -f azureml/components/train_hazard/rai_check.yml
```
