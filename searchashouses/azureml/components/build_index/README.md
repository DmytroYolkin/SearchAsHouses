# build_index

Embeds every alert with the trained matcher and saves a FAISS index, so the models service can find the alerts nearest to a listing in milliseconds. Built in #23; runs in the training pipeline after train_matcher (#30).

## How it works
- **Inputs:** the matcher model folder (train_matcher) and the `documents` output of build_pairs. All alerts are indexed, test alerts too: a test listing must be able to find its alert.
- **Index:** `faiss.IndexFlatIP` on vectors normalized to length 1, so the inner product is the cosine similarity. Flat means exact search over all vectors: 12,135 alerts x 384 numbers = 18.6 MB, so an approximate index would save nothing.
- **References:** `alerts.jsonl` maps row i of the index to its alert (alert_id, category, risk_types, publication_date), with the alert details from the validated alerts (product, brand, name, model, danger, url; #136). Since #70 every reference also holds the embedded alert `text` and the `barcodes`: the re-ranker in the models service reads them exactly as train_reranker did. The models service never returns these two fields.
- **Self-check:** the first 200 alert texts must find their own alert as top 1 (`self_top1`, logged to MLflow inside Azure ML).

## Files
| File | What |
|---|---|
| `src/build_index.py` | `build`, `search`, `save`, `load` (faiss + numpy) and `main` (loads the SentenceTransformer only there, so the tests can use a fake encoder) |
| `component.yml` | inputs `matcher`, `documents`, `alerts`; output `index` |

## Run locally
From `searchashouses/`:
```bash
python azureml/components/build_index/src/build_index.py --matcher <train_matcher model folder> --documents <build_pairs documents folder> --index <folder>
python -m pytest tests/components/test_build_index.py
```
Register: `az ml component create -f azureml/components/build_index/component.yml`.
