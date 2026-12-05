#!/usr/bin/env bash
# Azure OpenAI resource for the review note (#43; LLM chosen in #3).
# S0 has no base fee: you pay per token (gpt-4.1-mini ~ $0.0004 per note). Delete it when Azure
# spending stops:  az cognitiveservices account delete -n $NAME -g $GROUP && az cognitiveservices account purge ...
# Run from the repo root. Writes the endpoint, key and deployment into the git-ignored .env;
# the key is never printed.
set -euo pipefail
GROUP=rg-searchashouses
NAME=aoai-searchashouses
LOCATION=swedencentral
DEPLOYMENT=gpt-4.1-mini

az cognitiveservices account create -n "$NAME" -g "$GROUP" -l "$LOCATION" --kind OpenAI --sku S0 \
  --custom-domain "$NAME" --yes --query "{name:name, state:properties.provisioningState}" -o tsv
az cognitiveservices account deployment create -n "$NAME" -g "$GROUP" \
  --deployment-name "$DEPLOYMENT" --model-name gpt-4.1-mini --model-version 2025-04-14 \
  --model-format OpenAI --sku-name GlobalStandard --sku-capacity 10 \
  --query "{deployment:name, model:properties.model.name, version:properties.model.version}" -o tsv

endpoint=$(az cognitiveservices account show -n "$NAME" -g "$GROUP" --query properties.endpoint -o tsv)
key=$(az cognitiveservices account keys list -n "$NAME" -g "$GROUP" --query key1 -o tsv)
touch .env
grep -v -e '^AZURE_OPENAI_ENDPOINT=' -e '^AZURE_OPENAI_API_KEY=' -e '^AZURE_OPENAI_DEPLOYMENT=' .env > .env.tmp || true
{ cat .env.tmp; echo "AZURE_OPENAI_ENDPOINT=$endpoint"; echo "AZURE_OPENAI_API_KEY=$key"; echo "AZURE_OPENAI_DEPLOYMENT=$DEPLOYMENT"; } > .env
rm -f .env.tmp
echo "endpoint and key written to .env (key not shown)"
