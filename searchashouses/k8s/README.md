# k8s

Kubernetes manifests for the local cluster, managed with kustomize. Commands run from `searchashouses/`.

## The local cluster (#2)
A k3d cluster (k3s in Docker), the same tool as in lab 3.1, defined in `k3d-cluster.yaml`. Needs Docker Desktop running.

| What | Value |
|---|---|
| Cluster / kubectl context | `searchashouses` / `k3d-searchashouses` |
| Nodes | 1 server (control plane) + 1 agent, k3s v1.31.5 |
| Kubernetes API | `https://127.0.0.1:6550` (this laptop only) |
| Ingress | `http://localhost:8080` -> built-in Traefik -> the gateway (#49) |
| Storage | StorageClass `local-path` (default), used by the index PersistentVolume (#51) and Postgres (#54) |

- Create: `k3d cluster create --config k8s/k3d-cluster.yaml`
- Check: `kubectl --context k3d-searchashouses get nodes`
- Stop/start: `k3d cluster stop searchashouses` / `k3d cluster start searchashouses`

## How deploy.yml reaches it (#57, #58)
The API listens on 127.0.0.1 only, so GitHub-hosted runners cannot reach it. `deploy.yml` runs on a **self-hosted runner on this laptop** with labels `self-hosted, k8s`, as the same user, so it uses `~/.kube/config` with the context `k3d-searchashouses`. The runner is started only while deploying. The repo is public, so self-hosted jobs only run on `push`, `workflow_dispatch` or `schedule` (events only people with write access can start), and pull requests from forks never reach the runner (#57).

### The runner (#57)
| What | Value |
|---|---|
| Name / labels | `laptop-k8s` / `self-hosted`, `Windows`, `X64`, `k8s` |
| Version | actions/runner v2.338.2 (zip checked against the SHA-256 of the release) |
| Folder | `$HOME\actions-runner` (outside the repo; `.runner` and `.credentials` stay there) |
| Mode | not a Windows service: started by hand only while needed, stopped with Ctrl+C |
| Job shell | Windows PowerShell (`shell: powershell` in the workflow steps) |

- Install once (PowerShell, in `$HOME\actions-runner`): download `actions-runner-win-x64-<version>.zip` from github.com/actions/runner/releases, check its SHA-256, extract, then
  `.\config.cmd --unattended --url https://github.com/DmytroYolkin/SearchAsHouses --token <registration token> --name laptop-k8s --labels k8s --work _work`
  (the one-hour registration token comes from Settings > Actions > Runners > New, or `gh api -X POST repos/DmytroYolkin/SearchAsHouses/actions/runners/registration-token -q .token`; never store it).
- Start: `powershell -File k8s/start_runner.ps1` (checks the cluster first; the runner shows "Idle" in Settings > Actions > Runners).
- Check: run the workflow **Runner check** (`runner-check.yml`, workflow_dispatch): `kubectl get nodes` + the app's pods from a GitHub Actions job.
- Remove: `.\config.cmd remove --token <removal token>`.

Safety rules (public repo):
- Settings > Actions > "Approval for running fork pull request workflows from contributors" = **all external contributors**.
- Only `push`, `workflow_dispatch` and `schedule` workflows may use `runs-on: [self-hosted, ...]`; no workflow uses `pull_request_target`. `tests/ci/test_self_hosted_runner.py` checks both in CI.
- The runner check checks out no code; it only runs kubectl.

## Deploy a bundle (#58)
`k8s/deploy.ps1` does the whole deploy; `deploy.yml` (Actions > Deploy > Run workflow, input `bundle_version`) runs it on the runner with `-Push`. By hand, from `searchashouses/` (needs `az login` for the download):

```powershell
powershell -File k8s/deploy.ps1 -Overlay staging -BundleVersion 4      # staging first (#60)
powershell -File k8s/deploy.ps1 -Overlay production -BundleVersion 4 -ImageReady -SkipFetch
```
`-BaseImage` is optional: without it the newest models base image that images.yml pushed from main is used (#170).

1. `fetch_bundle.py --version <v>` -> `services/models/bundle/` (skip with `-SkipFetch`).
2. `docker build -f services/models/Dockerfile.bundle` on the base image -> `ghcr.io/dmytroyolkin/searchashouses-models:bundle-<v>`; `-Push` pushes it to GHCR.
3. `k3d image import --mode direct` (the default mode failed on the 2.6 GB image; ~8 min). `-ImageReady` skips build, push and import.
4. A generated overlay `k8s/.deploy/<overlay>/` (git-ignored) = `k8s/overlays/<overlay>` with that models image; `kubectl apply -k`; wait for the rollouts. The init container copies the new bundle's index to the PersistentVolume (#51).
5. Smoke test: POST `/screen` with `data/samples/listing_nl.json` must answer 200 with `bundle_version` = `<v>` (production: through the ingress; staging: through `kubectl port-forward svc/gateway 18000:8000`).
6. Production only (not with `-NoTag`): `services/models/production_tag.py --set <v>` moves the registry tag `stage=production` to this bundle (#59).

**Staging and production (#60):** two namespaces from `overlays/staging` (`searchashouses-staging`, own index volume and database, not on the ingress) and `overlays/production` (`searchashouses`, ingress `http://localhost:8080`). Secrets per namespace: `bash searchashouses/k8s/create_secret.sh searchashouses-staging`. deploy.yml has three jobs: `staging` (build, push, import, deploy, smoke test) -> `production` (GitHub environment `production`: the run waits until I click "Approve and deploy"; then apply + smoke test with the imported image, no Azure login) -> `production-tag` (GitHub-hosted, environment `azure-ml`: moves the registry tag).

**Deploy gate (#59):** train.yml passes the bundle tagged `stage=production` to evaluate, which scores both matchers on the same test set. Only when the deploy flag is true (higher recall@10, no lower precision) does train.yml start deploy.yml with the new bundle version; the run waits until the laptop runner is started (`k8s/start_runner.ps1`, GitHub drops a queued job after 24 hours). Check the production version with `python services/models/production_tag.py`.

## Weekly index refresh (#66)
CronJob `refresh-index` (`base/refresh-index.yaml`): Fridays 20:00 UTC, the models image (same matcher as the running bundle) on the `models-index` volume; `concurrencyPolicy: Forbid`; a run missed while the laptop was off starts within 3 days (`startingDeadlineSeconds`).

- Secret once (and every 90 days), from the repo root after `az login`: `bash searchashouses/k8s/create_alerts_secret.sh` -> Secret `alerts-reader` with `ALERTS_CONTAINER_URL` and a SAS token (read + list on the `alerts` container only, HTTPS only), tied to the stored access policy `refresh-index`; deleting that policy revokes the token.
- Run now: `kubectl -n searchashouses create job --from=cronjob/refresh-index manual-1`, then `kubectl -n searchashouses logs job/manual-1`.
- Check: `curl http://127.0.0.1:8080/model-info` -> `index.refreshed_at`, `index.alerts`.

## Weekly monitor (#79)
`monitor.py` reads the screenings and guardrail events of the last 7 days from Postgres. The SQL runs inside the postgres pod, so no password is used, and only counts come back. It checks two signals:
- **Drift:** the share of screenings without a close alert (top score < 0.45, or no alert at all). It is compared with the 4 weeks before; a change of more than 20 points is an alarm. A fixed level cannot be calibrated without real BelBazaar traffic.
- **Guardrail rate:** the share of note screenings (llm-guard asked) with a G2-G7 event (injection, rejected LLM note, fallback); G1 cleaning does not count. More than 0.20 is an alarm.

A window with fewer than 20 screenings gives "not enough data", never an alarm.

`.github/workflows/monitor.yml` runs it on Mondays 07:00 UTC on the self-hosted runner (it waits for the runner; GitHub drops a run after 24 h). On an alarm it opens an issue `[monitoring] Weekly monitor: ...` (labels area:monitoring, type:bug), or comments on the one that is still open. The report holds counts only.
- Locally: `python k8s/monitor.py` (add `--max-guardrail-rate 0 --min-screenings 1` to force an alarm).
- Forced test from GitHub: `gh workflow run monitor.yml -f max_guardrail_rate=0 -f min_screenings=1` (with the runner started).
