#!/usr/bin/env bash
# Create (or update) the Kubernetes Secret with the Azure OpenAI endpoint and key from .env (#50).
# Run from the repo root. The values go straight from .env to the cluster: they are never printed
# and never written to a file in the repo. Without this Secret, llm-guard writes template notes.
set -euo pipefail
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
grep -E '^AZURE_OPENAI_(ENDPOINT|API_KEY)=' .env > "$tmp"
kubectl --context k3d-searchashouses -n searchashouses create secret generic llm-guard-secrets \
  --from-env-file="$tmp" --dry-run=client -o yaml \
  | kubectl --context k3d-searchashouses apply -f - > /dev/null
echo "secret llm-guard-secrets: $(wc -l < "$tmp") keys from .env (values not shown)"
