#!/usr/bin/env bash
# Create (or renew) the Secret alerts-reader for the refresh-index CronJob (#66). Run from the
# repo root after `az login`; needs .env (AZURE_RESOURCE_GROUP, AZUREML_WORKSPACE).
#   ALERTS_CONTAINER_URL  https://<storage account>.blob.core.windows.net/alerts
#   ALERTS_SAS            SAS token: read + list on the `alerts` container only, HTTPS only
# The token is tied to the stored access policy "refresh-index" on the container (90 days), so
# it can be revoked without touching the storage key: delete or change that policy.
# The values go straight to the cluster: never printed, never written into the repo.
set -euo pipefail
DAYS=${1:-90}
K="kubectl --context k3d-searchashouses -n searchashouses"
set -a
source <(grep -E '^(AZURE_RESOURCE_GROUP|AZUREML_WORKSPACE)=' .env | tr -d '\r')
set +a

account=$(az ml datastore show -n alerts -g "$AZURE_RESOURCE_GROUP" -w "$AZUREML_WORKSPACE" \
  --query account_name -o tsv)
key=$(az storage account keys list -n "$account" -g "$AZURE_RESOURCE_GROUP" --query "[0].value" -o tsv)
expiry=$(date -u -d "+$DAYS days" +%Y-%m-%dT%H:%MZ)

policy() { # create the policy once, afterwards only move its expiry
  az storage container policy "$1" --container-name alerts --name refresh-index \
    --permissions rl --expiry "$expiry" --account-name "$account" --account-key "$key" -o none
}
policy create 2> /dev/null || policy update

sas=$(az storage container generate-sas --name alerts --policy-name refresh-index --https-only \
  --account-name "$account" --account-key "$key" -o tsv)

tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
printf 'ALERTS_CONTAINER_URL=https://%s.blob.core.windows.net/alerts\nALERTS_SAS=%s\n' \
  "$account" "$sas" > "$tmp"
$K create secret generic alerts-reader --from-env-file="$tmp" --dry-run=client -o yaml \
  | $K apply -f - > /dev/null
echo "secret alerts-reader: read/list on container alerts until $expiry (values not shown)"
