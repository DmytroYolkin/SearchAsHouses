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

- **Timeouts:** hazard 4 h, matcher 3 h, the other steps 1 h.

```bash
az ml job create -f azureml/pipelines/train_pipeline.yml --set inputs.git_commit=$(git rev-parse HEAD)
# a new data version:
az ml job create -f azureml/pipelines/train_pipeline.yml --set inputs.git_commit=$(git rev-parse HEAD) inputs.alerts.path=azureml:safetygate_alerts:2 inputs.alerts_version=2
```
Cost: cpu-cluster (Standard_D4s_v3, $0.204/h), a full run about 1.5 h (~$0.30), less with reuse. Run `python azureml/setup/check_idle.py` afterwards.

## rai_pipeline.yml (#74)
Responsible AI dashboard + scorecard for the hazard classifier, one risk type at a time (default `Chemical`). Built from the `azureml` registry's tabular RAI components 0.22.0: the text component was removed in August 2025, so the classifier is wrapped as a binary sklearn-flavour MLflow model (`hazard-rai`, see `components/train_hazard/README.md`, #73).

`rai_data -> constructor -> error_analysis -> gather -> scorecard`

| Step | What |
|---|---|
| `rai_data` | `hazard_rai.py data` (environment train-cpu): train table (50 training alerts: see below), test table (933 EN/NL/FR listing views of the 295 test alerts), `cohorts.json` for the scorecard |
| `constructor` | `rai_tabular_insight_constructor`: loads `hazard-rai` (installs CPU torch + transformers from its conda.yaml), scores the test table; string columns declared categorical |
| `error_analysis` | `rai_tabular_erroranalysis`: error tree (depth 3) over language, view, category, origin and words; heatmap over language x category |
| `gather` | `rai_tabular_insight_gather`: one dashboard, linked to the model `hazard-rai` (studio: Models -> hazard-rai -> Responsible AI) |
| `scorecard` | `rai_tabular_score_card`: PDF with accuracy/recall/precision/F1 and their targets (`rai_scorecard.json`), data explorer, recall and precision gaps over language and origin, predefined cohorts (English, Dutch, French, Titles, Descriptions, Clothing and textiles) |

- **Not used:** the explanation component (with the text as one categorical column, a feature importance would only say "text"); counterfactual and causal (text inputs cannot be changed feature by feature).
- **Cohort filters:** an `includes` filter names a category by its position in the sorted values of the test table (erroranalysis encodes columns with sklearn's OrdinalEncoder), so `rai_data` writes `cohorts.json` from the same table instead of a fixed file.
- **Small train table:** the error analysis component calls `compute()` on the whole dashboard, which also runs the data balance manager the constructor adds for every categorical column. Data balance compares every pair of values per column over train + test, so the `text` column grows with the square of the number of texts: with 1,000 train rows (1,933 texts) error analysis ran over 1 h and was cancelled (`purple_music_y6nzhpf61z`). The train table is used for nothing else here (no explanation step), so it has 50 rows.
- **Inputs:** `documents` and `test` = build_pairs outputs of `good_tray_4gmz2csv1m` (bundle 5; bundles 7-10 reused them) by path, `model` / `model_info` = `hazard-rai:2`, `label`.

```bash
az ml job create -f azureml/pipelines/rai_pipeline.yml
```
Cost: cpu-cluster, five steps one after another, about 1 h (~$0.20; error analysis ~15-20 min of it); each RAI step pulls the responsibleai-tabular image and installs torch. Run `python azureml/setup/check_idle.py` afterwards.
