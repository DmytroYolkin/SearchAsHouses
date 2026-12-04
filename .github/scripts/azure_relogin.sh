#!/usr/bin/env bash
# Renew the Azure CLI login inside a GitHub Actions job (#128).
# azure/login gives the CLI a token of about 1 hour, and the GitHub OIDC token it was made from
# expires after 5 minutes, so the CLI cannot renew it by itself. This asks GitHub for a fresh
# OIDC token (the job needs "permissions: id-token: write") and logs in with it again.
# Needs AZURE_CLIENT_ID, AZURE_TENANT_ID and AZURE_SUBSCRIPTION_ID in the environment.
set -euo pipefail
token=$(curl -sS -H "Authorization: bearer $ACTIONS_ID_TOKEN_REQUEST_TOKEN" \
  "$ACTIONS_ID_TOKEN_REQUEST_URL&audience=api://AzureADTokenExchange" | jq -r .value)
echo "::add-mask::$token"
az login --service-principal -u "$AZURE_CLIENT_ID" -t "$AZURE_TENANT_ID" \
  --federated-token "$token" --output none
az account set --subscription "$AZURE_SUBSCRIPTION_ID"
echo "Azure login renewed at $(date -u +%H:%M)"
