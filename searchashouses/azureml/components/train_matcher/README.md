# train_matcher

Fine-tunes the multilingual sentence encoder that matches a marketplace listing to the Safety Gate alerts about the same product. build_index (#23) stores the alert vectors in FAISS, and the models service finds the nearest alerts of a listing. Built in #21 (code), #22 (component.yml, MLflow, cluster run).

## How it works
- **Input:** the `train` output of build_pairs (`pairs.jsonl`). Each pair has:
  - an anchor: a listing-like view of an alert (seller title or description)
  - a positive: the alert text
  - a negative: a similar ABO listing of another brand
- **Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (pinned revision, the same base as train_hazard), mean pooling, 384-dimensional vectors, cosine similarity. Only the top 4 of the 12 layers learn, so it trains on CPU.
- **Loss:** `MultipleNegativesRankingLoss`. In a batch of 32 pairs, each anchor must be closer to its own alert text than to the 31 other alert texts and the 32 hard negatives.
- **Batches without duplicates:** an alert or text never appears twice in a batch. Otherwise the loss would punish the model for a right answer.
- **No Trainer:** sentence-transformers' Trainer needs `datasets` and `accelerate`, which are not in train-cpu. A plain PyTorch loop calls the library's loss directly, so no new environment is needed.
- **Validation:** 5% of the alerts (all their views) are held out. Recall@10 of their anchors against all alert texts is measured before and after training.
- **MLflow (in Azure ML):**
  - the settings as parameters
  - `train_loss` every 20 batches and `epoch_loss` per epoch
  - `val_recall_at_10_before`, `val_recall_at_10`, `final_epoch_loss`, sizes and time as metrics
  - `matcher_config.json` as a file

## Files
| File | What |
|---|---|
| `src/matcher_pairs.py` | Pair loader, split by alert, batches without duplicates, recall@k (standard library only, tested in CI) |
| `src/train_matcher.py` | Model, freezing, training loop, validation, saving, MLflow logging (needs torch + sentence-transformers: environment `train-cpu`) |
| `component.yml` | Azure ML component: input `pairs`, settings `epochs`, `batch_size`, `lr`, `unfreeze_layers`, `max_pairs`, `val_share`, `seed`; output `model` |
| `cluster_run.yml` | Sample run on the cluster: validate_alerts:1 -> build_pairs:1 -> train_matcher with `max_pairs: 2000` (30 min timeout) |

## Output folder
The saved SentenceTransformer (`SentenceTransformer(<folder>)` loads it), plus:
- `matcher_config.json`: base model, revision, max_length, trainable layers
- `metrics.json`: validation recall@10 before and after, loss, sizes, time

## Run locally
From `searchashouses/`, with torch and sentence-transformers installed (versions as in `azureml/environments/train-cpu.conda.yml`):
```bash
python azureml/components/train_matcher/src/train_matcher.py --pairs <build_pairs train folder> --output <folder> --max-pairs 2000   # about 4 min
python -m pytest tests/components/test_train_matcher.py
```

Sample run on the cluster and registration (Azure, costs credit: about 10-15 min, ~$0.05):
```bash
az ml job create -f azureml/components/train_matcher/cluster_run.yml
az ml component create -f azureml/components/train_matcher/component.yml
```
