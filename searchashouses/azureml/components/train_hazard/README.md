# train_hazard

Trains the multilingual multi-label hazard classifier: it reads a product text and gives a probability for every risk type (Chemical, Choking, Electric shock, ...), with one decision threshold per risk type. Built in #24 (code), #25 (component.yml, MLflow, cluster run); the sweep comes in #71.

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
- **MLflow (in Azure ML):** the settings as parameters, `train_loss` per epoch, `val_macro_f1`, `val_macro_f1_at_0_5`, `f1_<label>` and `threshold_<label>` as metrics, and `hazard_config.json` as a file.

## Files
| File | What |
|---|---|
| `src/hazard_labels.py` | Labels, class weights, threshold choice, F1 (standard library only, tested in CI) |
| `src/train_hazard.py` | Model, training loop, saving, MLflow logging (needs torch + transformers: environment `train-cpu`) |
| `component.yml` | Azure ML component: input `documents`, settings `epochs`, `unfreeze_layers`, `lr`, `val_share`, `seed`; output `model` |
| `cluster_run.yml` | Pipeline job for a cluster run: validate_alerts:1 -> build_pairs:1 -> train_hazard (4 h timeout) |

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
