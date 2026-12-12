# train_reranker

Trains the re-ranker (#69): it re-orders the matcher's top 20 alerts for a listing. The matcher (a bi-encoder) turns the listing and every alert into vectors separately, which is fast enough to search all 12,000 alerts but weak at details such as model numbers. The re-ranker reads the listing and one candidate alert together and adds exact-match features, so it can put the right alert first.

Score of one (listing, alert) candidate = one linear layer over:
- the cross-encoder score (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1, Apache 2.0, trained for search relevance in 14 languages including Dutch, French and English; revision pinned in `src/reranker_model.py`)
- barcode, brand and model-number match (0/1, `src/reranker_features.py`, same rules as the code_match baseline of #26)
- the matcher's cosine

Training: the build_pairs train anchors are the queries (3,000 sampled, seed 42); each gets its top 20 from the matcher + FAISS index; a training group = the right alert + the 7 best-ranked wrong ones; softmax cross-entropy over the group (the right alert must score highest). Only the top 4 of 12 cross-encoder layers, its head and the linear layer learn. Queries whose alert is not in the top 20 are left out: the re-ranker cannot bring such an alert back.

Logged (MLflow + `metrics.json`): recall@1/5/10 of the matcher order and of the re-ranked order on held-out train alerts (`val_*`) and on the test queries (`test_*`, also per language), the learned weights (`weight_*`) and the time per query (`*_rerank_ms_per_query`).

Files: `component.yml`, `src/` (`train_reranker.py`, `reranker_model.py`, `reranker_data.py`, `reranker_features.py`), `cluster_run.yml` (the re-ranker alone on the outputs of an earlier pipeline run). Unit test: `tests/components/test_train_reranker.py`.

In the training pipeline the step runs after build_index; its output goes into the bundle as `reranker/` (register_bundle, #70). The models service imports `reranker_model.py` and `reranker_features.py` from this folder (copied into its image), so a listing is scored in /candidates with exactly the code used here.

Run (from `searchashouses/`): `az ml job create -f azureml/components/train_reranker/cluster_run.yml` (about 30 min on cpu-cluster, ~$0.10).

Run bubbly_puppy_n83jt1zxjb (2026-12-10, 2,821 training groups, 27 min): on the 933 test queries recall@1 0.789 -> 0.871, recall@5 0.880 -> 0.901, recall@10 0.9025 -> 0.912 (the top 20 limit is 0.9185); weights cross-encoder 1.24, model 0.75, cosine 0.74, brand 0.46, barcode 0 (the build_pairs views hold no barcodes); 421 ms per listing on 4 vCPU.
