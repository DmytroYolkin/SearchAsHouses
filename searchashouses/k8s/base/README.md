# k8s/base

The shared manifests for the local k3d cluster (kustomize). Built in #49, #50, #51, #54 and #66. Secrets are created from `.env`, never stored here. Commands run from `searchashouses/`.

## What is here (#49)
| File | What |
|---|---|
| `namespace.yaml` | namespace `searchashouses` |
| `models.yaml` | Deployment + ClusterIP Service `models:8001`; requests 500m CPU / 1.5 GiB, limits 2 CPU / 2.5 GiB |
| `llm-guard.yaml` | Deployment + ClusterIP Service `llm-guard:8002`; requests 250m / 1 GiB, limits 2 / 2 GiB |
| `gateway.yaml` | Deployment + ClusterIP Service `gateway:8000` + Ingress (Traefik, path `/`); requests 50m / 96 MiB, limits 500m / 256 MiB; `MODELS_URL`, `LLM_GUARD_URL` |
| `config.yaml` | ConfigMap `searchashouses-config` (#50): service URLs, `LLM_ENABLED`, `INJECTION_CLASSIFIER`, `AZURE_OPENAI_DEPLOYMENT`; read by gateway and llm-guard with `envFrom` |
| `index-pvc.yaml` | PersistentVolumeClaim `models-index` (1 GiB, local-path) for the FAISS index (#51) |
| `postgres.yaml` | Postgres 17.11 StatefulSet `postgres` (1 replica, volumeClaimTemplate `data` 1 GiB, pg_isready probes, req 100m/128 MiB, lim 500m/512 MiB) + headless Service `postgres:5432` (#54) |
| `kustomization.yaml` | the resources, the namespace and the image tags in one place (deploy.yml changes them, #58) |

The models and llm-guard services are internal; BelBazaar reaches only the gateway, at **http://localhost:8080** (the k3d port mapping -> Traefik -> the Ingress).

## Images
Until the images are in GHCR (#48), they are loaded straight into the cluster, so no registry or pull secret is needed (`imagePullPolicy: IfNotPresent`):
```bash
k3d image import searchashouses-gateway:1 searchashouses-models:2 searchashouses-llm-guard:1 -c searchashouses
```

## Deploy and check
```bash
kubectl --context k3d-searchashouses apply -k k8s/base
kubectl --context k3d-searchashouses -n searchashouses get pods
curl localhost:8080/health
curl -X POST localhost:8080/screen -H "Content-Type: application/json" -d @data/samples/listing_nl.json
```
Measured (#49):
- all 3 pods Running
- `/health` through the ingress `{"status":"ok","models":"ok","llm_guard":"ok"}` about 20 s after the start
- `/screen` returns `possible_match` with SR/03331/26
- memory: models ~1.1 GB, llm-guard ~0.5 GB, gateway 38 MB

## Probes, ConfigMap and Secret (#50)
- **Probes:** every container has three, on `/health`:
  - a **startup probe**: every 5 s; up to 180 s for models and llm-guard, which load their models first, and 60 s for the gateway
  - a **readiness probe**: every 10 s; traffic goes only to ready pods, so a rolling update has no downtime
  - a **liveness probe**: every 20 s; after 3 failures the container is restarted
- **Secrets:** `k8s/create_secret.sh` makes both from `.env`:
  - `llm-guard-secrets`: `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`
  - `postgres-secrets`: `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` (#54)
  - It is created from `.env` by `k8s/create_secret.sh`; the values are never printed and never in git.
  - llm-guard reads it with `envFrom` (`optional: true`); without it, every note is the template.
  ```bash
  bash searchashouses/k8s/create_secret.sh      # from the repo root
  ```
- **Measured (#50):**
  - `kubectl describe pod` shows the three probes
  - a deleted gateway pod was back and Ready after 7 s
  - `/screen` through the ingress: ~0.36 s without the note, 5-6 s with the LLM note (2 s in plain Docker; the 2-CPU limit on llm-guard is the likely reason, looked at in #53)

## The index on a PersistentVolume (#51)
- The models pod mounts the PVC `models-index` at `/data` and reads the index from `INDEX_PATH=/data/index`. It no longer reads from the copy inside the image.
- The init container `copy-index` (the same image) copies `/bundle/index` to the volume, but **only when the volume holds another bundle version**, compared through `BUNDLE_VERSION.txt`.
  - A new bundle never runs with an old index.
  - Alerts that the refresh-index CronJob (#66) adds are kept until the next bundle.
- `fsGroup: 10001` makes the volume writable for the image's non-root user.
- Measured (#51):
  - `kubectl get pvc` -> `models-index Bound`
  - the first start logged "copied the index of bundle 2"
  - after deleting the pod: "index on the volume is already bundle 2", with the same file timestamp

## Postgres (#54)
- A StatefulSet gives a stable pod name (`postgres-0`) and its own volume (`data-postgres-0`), which is kept when the pod is deleted.
- The headless Service gives the name `postgres` inside the cluster.
- User, password and database come from `postgres-secrets`, made from `.env` by `create_secret.sh`; the manifest has no password.
- Measured (#54):
  - `kubectl get statefulset postgres` -> 1/1
  - a row written before `kubectl delete pod postgres-0` was still there afterwards
