# k8s/overlays

Environment-specific changes on top of base (#60):
- `staging/`: namespace `searchashouses-staging`, no Ingress (reach it with `kubectl -n searchashouses-staging port-forward svc/gateway 18000:8000`). Own PersistentVolumes for the index and postgres.
- `production/`: namespace `searchashouses` (used since #49, so its volumes and data stay), gateway on `http://localhost:8080`.

`k8s/deploy.ps1 -Overlay staging|production` adds the models image of the bundle on top (generated overlay in `k8s/.deploy/<overlay>/`).

Apply: `kubectl apply -k k8s/overlays/staging`. Commands run from `searchashouses/`.
