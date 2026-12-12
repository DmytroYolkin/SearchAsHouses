# azureml/pipelines

Pipeline jobs that chain the components: `train_pipeline.yml` (#30) and `rai_pipeline.yml` (#74, with `rai_scorecard.json`). Commands run from `searchashouses/`.

## train_pipeline.yml (#30)
`validate_alerts -> build_pairs -> train_hazard + train_matcher -> build_index -> evaluate -> register_bundle`, from the raw alerts to a registered `searchashouses-bundle`.

- **Components from the repo:** the steps point at `../components/<name>/component.yml`, not at registered versions. The code that runs is the code of the commit in the `git_commit` input, which register_bundle writes into the bundle tags. Steps whose code and inputs did not change are reused by Azure ML.
- **Inputs:**

  | Input | What |
  |---|---|
  | `alerts` + `alerts_version` | data asset and its version string; they must match |
  | `listings` + `listings_version` | data asset and its version string; they must match |
  | `git_commit` | default `unknown`, which register_bundle refuses, so a bundle is never registered without its commit |
  | `matcher_max_pairs` | 0 = all pairs; a small number for a quick test |

- **Hazard sweep (#71):** the `hazard` step is a sweep job over train_hazard: epochs {3, 4, 5}, trainable layers {2, 4, 6}, lr {5e-5, 1e-4, 2e-4}, random sampling (no seed: the seed form is refused in a pipeline, #205), 4 trials, one at a time (quota: one D4s_v3 node), ranked on `val_views_macro_f1` = macro-F1 on listing views of the validation alerts (logged per epoch; #209: ranking on alert texts picked a trial that was worse on the test listings); bandit early termination after epoch 2 (slack 5%). evaluate and register_bundle get the best trial's model. Search space from #113: the model is level with TF-IDF on alert texts and more capacity did not help, so the sweep stays near the defaults.
- **Timeouts:** hazard sweep 5 h (90 min per trial), matcher 3 h, the other steps 1 h; train.yml waits up to 6 h.

```bash
az ml job create -f azureml/pipelines/train_pipeline.yml --set inputs.git_commit=$(git rev-parse HEAD)
# a new data version:
az ml job create -f azureml/pipelines/train_pipeline.yml --set inputs.git_commit=$(git rev-parse HEAD) inputs.alerts.path=azureml:safetygate_alerts:2 inputs.alerts_version=2
```
Cost: cpu-cluster (Standard_D4s_v3, $0.204/h), a full run about 3 h without the sweep (~$0.60), less with reuse; the hazard sweep adds 4 trials of ~25-45 min (~2-3 h, ~$0.45-0.60). Run `python azureml/setup/check_idle.py` afterwards.

## rai_pipeline.yml (#74)
Responsible AI dashboard + scorecard for the hazard classifier, one risk type at a time (default `Chemical`). Built from the `azureml` registry's tabular RAI components 0.22.0: the text component was removed in August 2025, so the classifier is wrapped as a binary sklearn-flavour MLflow model (`hazard-rai`, see `components/train_hazard/README.md`, #73).

`rai_data -> constructor -> error_analysis -> gather` (the dashboard) and `rai_data -> scorecard` (our own scorecard)

| Step | What |
|---|---|
| `rai_data` | `hazard_rai.py data` (environment train-cpu): train table (50 training alerts: see below), test table (933 EN/NL/FR listing views of the 295 test alerts) |
| `constructor` | `rai_tabular_insight_constructor`: loads `hazard-rai` (installs CPU torch + transformers from its conda.yaml), scores the test table; string columns declared categorical |
| `error_analysis` | `rai_tabular_erroranalysis`: error tree (depth 3) over language, view, category, origin and words; heatmap over language x category |
| `gather` | `rai_tabular_insight_gather`: one dashboard, linked to the model `hazard-rai` (studio: Models -> hazard-rai -> Responsible AI) |
| `scorecard` | `hazard_rai.py scorecard` (environment train-cpu, our own step): loads `hazard-rai`, predicts the test table and writes `scorecard.md` + `scorecard.json` (accuracy/precision/recall against the targets of `rai_scorecard.json`, metrics per language, view, category and origin, the largest recall and precision gap over language and origin, cohorts English, Dutch, French, Titles, Descriptions, Clothing and textiles); the numbers also go to MLflow (`scorecard_*`, `cohort_*`, `gap_*`) |

- **Not used:** the explanation component (with the text as one categorical column, a feature importance would only say "text"); counterfactual and causal (text inputs cannot be changed feature by feature).
- **Own scorecard instead of `rai_tabular_score_card`:** the registry's score card reloads the saved dashboard with plain pickle in its own environment, without the model's conda.yaml, so it cannot import `hazard_rai` or torch (`ModuleNotFoundError: No module named 'hazard_rai'` in `sharp_hamster_647h61klbp`; the other RAI steps load the model through MLflow and install its packages). Our step gives the same content as Markdown + MLflow metrics, no PDF. Fairness gaps only compare groups with >= 30 rows and >= 10 positives (a group without the label has recall 0 by definition).
- **Small train table:** the error analysis component calls `compute()` on the whole dashboard, which also runs the data balance manager the constructor adds for every categorical column. Data balance compares every pair of values per column over train + test, so the `text` column grows with the square of the number of texts: with 1,000 train rows (1,933 texts) error analysis ran over 1 h and was cancelled (`purple_music_y6nzhpf61z`). The train table is used for nothing else here (no explanation step), so it has 50 rows.
- **Inputs:** `documents` and `test` = build_pairs outputs of `good_tray_4gmz2csv1m` (bundle 5; bundles 7-10 reused them) by path, `model` / `model_info` = `hazard-rai:2`, `label`.

```bash
az ml job create -f azureml/pipelines/rai_pipeline.yml
```
Cost: cpu-cluster, five steps one after another, about 1 h (~$0.20; error analysis ~15-20 min of it); each RAI step pulls the responsibleai-tabular image and installs torch. Run `python azureml/setup/check_idle.py` afterwards.
