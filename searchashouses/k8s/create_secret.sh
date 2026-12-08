#!/usr/bin/env bash
# Create (or update) the Kubernetes Secrets from .env (#50, #54). Run from the repo root.
#   bash searchashouses/k8s/create_secret.sh [namespace]   (default searchashouses = production;
#   searchashouses-staging for staging, #60)
#   llm-guard-secrets: AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY (llm-guard)
#   postgres-secrets:  POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB (postgres, gateway)
# The values go straight from .env to the cluster: never printed, never written into the repo.
set -euo pipefail
NAMESPACE=${1:-searchashouses}
K="kubectl --context k3d-searchashouses -n $NAMESPACE"
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT

make_secret() { # name, regex of the .env keys
  grep -E "$2" .env > "$tmp"
  $K create secret generic "$1" --from-env-file="$tmp" --dry-run=client -o yaml | $K apply -f - > /dev/null
  echo "secret $1 in $NAMESPACE: $(wc -l < "$tmp") keys from .env (values not shown)"
}
make_secret llm-guard-secrets '^AZURE_OPENAI_(ENDPOINT|API_KEY)='
make_secret postgres-secrets '^POSTGRES_(USER|PASSWORD|DB)='
