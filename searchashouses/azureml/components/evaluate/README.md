# evaluate

Scores the models and the baselines on the test split, logs every target metric to MLflow and sets the deploy flag.

Files: `component.yml` (inputs, outputs, environment, command) and `src/` (the code). Unit tests: `tests/components/test_baselines.py` and `tests/components/test_evaluate.py`. Built in #26, #27 and #28.

## Baselines (`src/baselines.py`, #26)
What the trained models must beat; evaluate imports one function per baseline:

| Function | Task | How |
|---|---|---|
| `bm25_rank(queries, documents, k)` | matching | Okapi BM25 word search over the alert texts (`documents` output of build_pairs); top k `(alert_id, score)` per query. Standard library only |
| `code_match(queries, alerts)` | matching | an 8/12/13/14-digit number in the listing that is an alert's barcode; otherwise the alert's brand as words + one of its model numbers (letters and digits only, at least 4 characters with a digit). Uses the validated alerts. Standard library only |
| `tfidf_lr(train_texts, train_targets, texts)` | risk types | TF-IDF of words and word pairs + one logistic regression per risk type (balanced class weights); returns probabilities. Needs scikit-learn (in train-cpu through sentence-transformers; pinned in requirements-dev.txt for CI) |

Local check on the real data (#26; 584 English test queries, 2,000 normal listings):
- BM25 recall@10: title view 0.990, description view 0.882.
- code_match: finds the alert for 54% of title queries and none of the descriptions. 0 false matches on normal listings.
- TF-IDF + LR: hazard macro-F1 0.510 on the test alerts (#25).

The English views copy words of the alert, so word search is very strong there. The trained matcher has to show its value on translated (#37) and hand-written (#34, #35) listings.

Register (after #27): `az ml component create -f azureml/components/evaluate/component.yml` (commands run from `searchashouses/`).
