# azureml/pipelines

Pipeline jobs that chain the components: `train_pipeline.yml` (#30) and `rai_pipeline.yml` (#74). Commands run from `searchashouses/`.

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
