#!/usr/bin/env bash
# Create or update the Azure ML schedule monthly-retrain (#78) with the newest safetygate_alerts
# version and the current git commit, so the monthly run trains on the newest registered alerts
# (ingest.yml adds a version every Friday) and its bundle is tagged with real versions.
# The schedule keeps the code of this folder as it is now (Azure ML stores a snapshot), so:
#   - run it from a clean checkout of a commit that is on GitHub (main after a merge);
#   - run it again after a new alerts version or a code change, or the monthly run keeps using
#     the ones it was created with (unchanged steps are then reused, so that run costs little).
# Needs: az login, az defaults for group + workspace (az configure --defaults ...), git.
# Run from the repo root or searchashouses/:  bash searchashouses/azureml/schedules/create_schedule.sh
# Disable after the hand-in: az ml schedule disable -n monthly-retrain
set -euo pipefail
cd "$(dirname "$0")/../.."  # searchashouses/

if [ -n "$(git status --porcelain -- azureml)" ]; then
  echo "azureml/ has uncommitted changes: commit and push them first (the run is tagged with the commit)" >&2
  exit 1
fi
commit=$(git rev-parse HEAD)
if [ -z "$(git branch -r --contains "$commit")" ]; then
  echo "commit $commit is not on GitHub yet: push it first" >&2
  exit 1
fi
version=$(az ml data list -n safetygate_alerts --query "max_by(@, &to_number(version)).version" -o tsv)
if ! [[ "$version" =~ ^[0-9]+$ ]]; then
  echo "could not read the newest safetygate_alerts version (got '$version')" >&2
  exit 1
fi

echo "monthly-retrain: safetygate_alerts:$version, commit $commit"
az ml schedule create -f azureml/schedules/monthly_retrain.yml \
  --set create_job.inputs.git_commit="$commit" \
        create_job.inputs.alerts.path="azureml:safetygate_alerts:$version" \
        create_job.inputs.alerts_version="$version" \
  --query "{name: name, enabled: is_enabled, trigger: trigger}" -o json
