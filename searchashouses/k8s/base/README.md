# k8s/base

The shared manifests for the local k3d cluster (kustomize). Built in #49, #50, #51, #54 and #66. Secrets are created from `.env`, never stored here. Commands run from `searchashouses/`.

## What is here (#49)
| File | What |
|---|---|
| `namespace.yaml` | namespace `searchashouses` |
| `models.yaml` | Deployment + ClusterIP Service `models:8001`; requests 500m CPU / 1.5 GiB, limits 2 CPU / 2.5 GiB |
| `llm-guard.yaml` | Deployment + ClusterIP Service `llm-guard:8002`; requests 250m / 1 GiB, limits 2 / 2 GiB |
| `gateway.yaml` | Deployment + ClusterIP Service `gateway:8000` + Ingress (Traefik, path `/`); requests 50m / 96 MiB, limits 500m / 256 MiB; `MODELS_URL`, `LLM_GUARD_URL` |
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
