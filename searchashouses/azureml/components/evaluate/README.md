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

## Metrics and deploy flag (`src/metrics.py`, #27)
Every scored test listing is a row: the right `alert_id` (None for a normal listing), a `group` (language/source) and the top-10 `results` [(alert_id, score)]. Standard library only.

| Function | What |
|---|---|
| `recall_at_k`, `recall_by_group` | share of matches whose right alert is in the top 10, overall and per language/source |
| `verdict_threshold` | the highest score that still catches 80% of the test matches (highest = fewest flags); if 80% is impossible, the lowest right-alert score |
| `precision_at` | of the flagged listings (best score >= threshold), the share that shows its right alert |
| `false_flags_per_1000` | flagged normal listings per 1,000 normal listings |
| `language_gap` | largest minus smallest recall over the languages, in points (None with one language) |
| `macro_f1` | hazard macro-F1 (mean F1 over the risk types) |
| `bootstrap_gap` | 95% interval of a difference between two models on resampled test rows (is it luck?) |
| `deploy_flag` | true without a production bundle; otherwise only with a higher recall@10 and no lower precision |

First real numbers (BM25 on the English test views, #27): recall@10 0.937, verdict threshold catches 80.1%, precision 0.732, **85 false flags per 1,000** normal listings (target <= 20).

## The component (`src/evaluate.py`, `component.yml`, #28)
- **Inputs:**
  - `matcher`, `index`, `hazard`: model outputs
  - `test`, `documents`: build_pairs outputs
  - `alerts`: validated alerts
  - `production`: optional folder of the bundle tagged `stage=production` (train.yml passes it, #59)
  - `feedback`: optional newest `officer_feedback` data asset (`decisions.jsonl`, train.yml passes it, #67)
  - `handwritten`: optional `handwritten_test` data asset (`<lang>.jsonl`, train_pipeline.yml passes the pinned version, #35)
- **Matching:** the matcher with the FAISS index, BM25 and the barcode/brand match each score the test pairs. For each one: `<method>_recall_at_10` (overall, per `<language>-<view>` group), `_language_gap`, `_verdict_threshold`, `_caught_at_threshold`, `_precision`, `_false_flags_per_1000`.
- **Risk types:**
  - the hazard model (encoder + mean pooling + head, loaded from its folder) against TF-IDF + LR on the test alerts
  - TF-IDF + LR gets thresholds from a random 15% validation part, as train_hazard does
  - output: `hazard_macro_f1`, `tfidf_macro_f1`, `hazard_gap_points` and its 95% bootstrap interval
  - the same on the EN/NL/FR listing views of the test alerts (build_pairs test queries with a right alert; what /screen classifies; the target since #113): `hazard_views_macro_f1`, `tfidf_views_macro_f1`, `hazard_views_gap_points` + `_low_points` / `_high_points`, and per language `hazard_views_<en/nl/fr>_...`; the bootstrap resamples whole alerts, so all views of an alert stay together (#199)
- **Deploy flag (#59):** without a production bundle the flag is true. Otherwise the production matcher encodes this run's alert texts into an exact index and answers the same test queries, so both matchers are measured on the same test set (old metrics.json files come from other test sets and cannot be compared). The flag needs a higher matcher recall@10 and no lower precision (`metrics.deploy_flag`); `production_recall_at_10`, `_precision`, `_false_flags_per_1000` and `_verdict_threshold` are logged too.
- **Officer feedback (#67):** `feedback_decisions`, `_confirmed`, `_not_a_match`, `_needs_more_info`, `feedback_officer_precision` (confirmed / judged possible matches) and `feedback_missed_matches` (confirmed on a no_match verdict). They describe the bundles that screened those listings, not the new one, and do not change the deploy flag.
- **Hand-written listings (#35):** each listing becomes the text the gateway sends (title. brand. description) and is answered by the matcher + index and by BM25. Logged: `handwritten_listings`, `handwritten_recall_at_10` and `_at_1`, `handwritten_recall_at_10_lang_<nl/fr>`, `handwritten_bm25_recall_at_10`, `handwritten_flag_rate` (share with a best score at or above the verdict threshold, i.e. possible_match) and `handwritten_caught_at_threshold` (share whose right alert reaches the threshold). Targets: recall@10 >= 0.60. No effect on the deploy flag.
- **Output `report`:** `metrics.json` (everything) and `deploy.json` (`deploy`, `verdict_threshold`, `production_found`, both recall@10 values). Inside Azure ML every number also goes to MLflow.
- `cluster_run.yml`: validate -> pairs -> matcher (2,000-pair sample) + hazard -> build_index -> evaluate. Unchanged steps are reused.

Register: `az ml component create -f azureml/components/evaluate/component.yml` (commands run from `searchashouses/`).
