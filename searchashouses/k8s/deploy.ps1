# Deploy one registered searchashouses-bundle to the local k3d cluster (issue #58).
# Run from searchashouses/. deploy.yml runs it on the self-hosted runner; by hand:
#   powershell -File k8s/deploy.ps1 -BundleVersion 4 -BaseImage searchashouses-models-base:local
# Steps:
#   1. download the bundle into services/models/bundle/ (fetch_bundle.py, needs an Azure login)
#   2. build the models image = base image + bundle (Dockerfile.bundle), tag bundle-<version>.
#      Without -BaseImage: the newest base image images.yml pushed from main (#170).
#   3. import it into k3d (no 2.6 GB pull); -Push also pushes it to GHCR first (needs docker
#      login ghcr.io). deploy.yml does not use -Push: its push-image job uploads it after
#      production, because a 1.5 GB layer takes ~70 min on the laptop's upload (#214).
#   4. kustomize: a generated overlay k8s/.deploy/<overlay>/ (git-ignored) = k8s/overlays/<overlay>
#      (staging or production, #60) with that image and the newest gateway and llm-guard images
#      from GHCR (#181; the k3d nodes pull them, the packages are public), then kubectl apply -k
#      and wait for the rollout. The models pod's init container copies the bundle's FAISS index
#      to the PersistentVolume because the bundle version changed (#51).
#   5. smoke test: POST /screen must answer 200 with this bundle version (production: through the
#      ingress; staging: through a kubectl port-forward, staging is not on the ingress).
#   6. production only: run the refresh-index CronJob once as a Job, so the alerts the weekly
#      refresh added since the bundle was trained are back in the new index (#216).
#   7. production only, unless -NoTag: registry tag stage=production moves to this version
#      (production_tag.py, #59): train.yml compares the next bundle with it (the deploy flag).
#      deploy.yml uses -NoTag and moves the tag in its own job (that job has the Azure login).
param(
    [Parameter(Mandatory = $true)] [string]$BundleVersion,
    [ValidateSet("staging", "production")] [string]$Overlay = "production",  # #60
    [string]$BaseImage = "",  # empty: the newest base image in GHCR (#170)
    [string]$GatewayImage = "",  # empty: the newest gateway image in GHCR (#181)
    [string]$LlmGuardImage = "",  # empty: the newest llm-guard image in GHCR (#181)
    [string]$Python = "python",
    [switch]$SkipFetch,  # the bundle is already in services/models/bundle/
    [switch]$ImageReady,  # the image is already built and imported: skip build, push and import
    [switch]$Push,
    [switch]$NoTag,  # do not move the stage=production tag (deploy.yml does it in its own job)
    [string]$Context = "k3d-searchashouses",
    [string]$Url = "http://127.0.0.1:8080"  # 127.0.0.1, not localhost: Windows tries IPv6 first (#52)
)
$ErrorActionPreference = "Stop"
if ($BundleVersion -notmatch '^\d+$') { throw "BundleVersion must be a number, got '$BundleVersion'" }
$Repo = "ghcr.io/dmytroyolkin/searchashouses-models"
$Image = "${Repo}:bundle-$BundleVersion"
$Namespace = if ($Overlay -eq "staging") { "searchashouses-staging" } else { "searchashouses" }

function Invoke-Native([string]$What, [scriptblock]$Command) {
    Write-Output "== $What"
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

# images.yml tags every service image with the commit it was built from. Take the newest commit on
# this branch's first-parent line (= merges into main) that changed the image's files and whose
# image is in GHCR; a commit whose images.yml run is still busy is skipped (#170, #181).
function Find-NewestImage([string]$Repository, [string[]]$Paths) {
    $commits = git log --first-parent -n 20 --format=%H HEAD -- @Paths
    foreach ($commit in $commits) {
        cmd /c "docker manifest inspect ${Repository}:$commit >nul 2>&1"  # cmd: no PowerShell stderr error
        if ($LASTEXITCODE -eq 0) { return "${Repository}:$commit" }
    }
    throw "no image in GHCR for the last 20 commits that changed $($Paths -join ', ')"
}

if (-not $SkipFetch) {
    Invoke-Native "Download bundle $BundleVersion" { & $Python services/models/fetch_bundle.py --version $BundleVersion }
}
if (-not $ImageReady) {  # the build needs the bundle folder; an imported image already has it
    $inFolder = (Get-Content services/models/bundle/BUNDLE_VERSION.txt -Raw).Trim()
    if ($inFolder -ne $BundleVersion) { throw "services/models/bundle holds bundle $inFolder, not $BundleVersion" }
}

if (-not $ImageReady -and -not $BaseImage) {
    # The base image also holds three pipeline modules for the index refresh (#66).
    $BaseImage = Find-NewestImage $Repo @("services/models", "azureml/components/validate_alerts/src",
        "azureml/components/build_pairs/src", "azureml/components/build_index/src")
}

# gateway and llm-guard (#181): before, the cluster kept the images imported by hand on 2026-12-05.
# deploy.yml passes staging's choice to the production job, so production runs what staging tested.
if (-not $GatewayImage) {
    $GatewayImage = Find-NewestImage "ghcr.io/dmytroyolkin/searchashouses-gateway" @("services/gateway")
}
if (-not $LlmGuardImage) {
    $LlmGuardImage = Find-NewestImage "ghcr.io/dmytroyolkin/searchashouses-llm-guard" @("services/llm_guard")
}
Write-Output "== Gateway image: $GatewayImage"
Write-Output "== llm-guard image: $LlmGuardImage"
$GatewayRepo, $GatewayTag = $GatewayImage -split ':(?=[^:/]+$)'  # split at the tag's colon
$LlmGuardRepo, $LlmGuardTag = $LlmGuardImage -split ':(?=[^:/]+$)'
if (-not $GatewayTag -or -not $LlmGuardTag) { throw "gateway and llm-guard images need a tag" }
if ($env:GITHUB_OUTPUT) {  # deploy.yml: the staging job's outputs for the production job
    Add-Content -Encoding ascii $env:GITHUB_OUTPUT "gateway_image=$GatewayImage", "llm_guard_image=$LlmGuardImage"
}

if (-not $ImageReady) {
    Write-Output "== Base image: $BaseImage"
    Invoke-Native "Build $Image on $BaseImage" {
        docker build -q -f services/models/Dockerfile.bundle --build-arg "BASE=$BaseImage" -t $Image services/models
    }
    if ($Push) { Invoke-Native "Push $Image to GHCR" { docker push -q $Image } }
    # --mode direct: the default "tools" mode failed on this 2.6 GB image (unexpected EOF); direct
    # streams it into each node (~8 min on the laptop).
    Invoke-Native "Import $Image into k3d" { k3d image import $Image -c searchashouses --mode direct }
}

# The image ID (content digest) goes into the pod templates (#175): the tag bundle-<v> stays the
# same when the same bundle is deployed on a newer base image, and without the ID kubectl apply
# would see no change, so the old models pod (old code) would keep running.
$ImageId = cmd /c "docker image inspect --format {{.Id}} $Image 2>nul"
if ($LASTEXITCODE -ne 0 -or -not $ImageId) { throw "image $Image is not in the local Docker" }
$ImageId = "$ImageId".Trim()
Write-Output "== Image ID: $ImageId"

# The generated overlay sets the three service images of k8s/overlays/<overlay> and stamps the
# models image ID on the models Deployment and the refresh-index CronJob (same image).
$OverlayDir = "k8s/.deploy/$Overlay"
New-Item -ItemType Directory -Force $OverlayDir | Out-Null
@"
# Generated by k8s/deploy.ps1 (#58, #60, #175, #181) for bundle $BundleVersion; git-ignored.
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources:
  - ../../overlays/$Overlay
images:
  - name: searchashouses-models
    newName: $Repo
    newTag: "bundle-$BundleVersion"
  - name: searchashouses-gateway
    newName: $GatewayRepo
    newTag: "$GatewayTag"
  - name: searchashouses-llm-guard
    newName: $LlmGuardRepo
    newTag: "$LlmGuardTag"
patches:
  - patch: |-
      apiVersion: apps/v1
      kind: Deployment
      metadata:
        name: models
      spec:
        template:
          metadata:
            annotations:
              searchashouses/models-image-id: "$ImageId"
  - patch: |-
      apiVersion: batch/v1
      kind: CronJob
      metadata:
        name: refresh-index
      spec:
        jobTemplate:
          spec:
            template:
              metadata:
                annotations:
                  searchashouses/models-image-id: "$ImageId"
"@ | Set-Content -Encoding ascii "$OverlayDir/kustomization.yaml"
Invoke-Native "kubectl apply -k $OverlayDir ($Namespace)" { kubectl --context $Context apply -k $OverlayDir }
Invoke-Native "Wait for the models rollout" {
    kubectl --context $Context -n $Namespace rollout status deploy/models --timeout=15m
}
# A new namespace (first staging deploy) starts everything; the gateway restarts until postgres
# answers, so wait for all of them before the smoke test. 20 minutes: a k3d node pulls a new
# llm-guard image (1.7 GB compressed) from GHCR in about 9 minutes (#181).
Invoke-Native "Wait for the other deployments" {
    kubectl --context $Context -n $Namespace rollout status deploy/gateway deploy/llm-guard --timeout=20m
}

$forward = $null
function Start-Tunnel {  # staging is not on the ingress: reach its gateway through a port-forward
    Start-Process kubectl -PassThru -WindowStyle Hidden -ArgumentList @(
        "--context", $Context, "-n", $Namespace, "port-forward", "svc/gateway", "18000:8000")
}
if ($Overlay -eq "staging") { $Url = "http://127.0.0.1:18000"; $forward = Start-Tunnel; Start-Sleep -Seconds 3 }
Write-Output "== Smoke test: POST $Url/screen"
$listing = Get-Content data/samples/listing_nl.json -Raw -Encoding UTF8 | ConvertFrom-Json
$listing.include_note = $false
$body = [System.Text.Encoding]::UTF8.GetBytes(($listing | ConvertTo-Json -Compress))
$answer = $null
foreach ($try in 1..12) {  # the gateway may need a few seconds to see the new models pod
    if ($forward -and $forward.HasExited) { $forward = Start-Tunnel; Start-Sleep -Seconds 3 }  # pod restarted
    try {
        $answer = Invoke-RestMethod -Method Post -Uri "$Url/screen" -Body $body -ContentType "application/json" -TimeoutSec 30
        break
    } catch { Write-Output "  try $try failed: $($_.Exception.Message)"; Start-Sleep -Seconds 5 }
}
if ($forward) { Stop-Process -Id $forward.Id -ErrorAction SilentlyContinue }
if ($null -eq $answer) { throw "smoke test: POST /screen did not answer 200" }
Write-Output ("  verdict {0}, top score {1:N3}, bundle {2}, {3} ms" -f $answer.verdict, $answer.top_score, $answer.bundle_version, $answer.latency_ms)
if ("$($answer.bundle_version)" -ne $BundleVersion) {
    throw "smoke test: the gateway answers with bundle $($answer.bundle_version), not $BundleVersion"
}
# A new bundle brings its training-time index (#51): the alerts the weekly refresh added are gone
# until the next Friday (#216). Run the refresh job now; it only adds missing alert IDs, so it is
# safe after every deploy. Production only: staging has no alerts-reader Secret (#212). A failed
# refresh warns but does not fail the deploy: the new bundle is already live and answering.
if ($Overlay -eq "production") {
    $job = "deploy-refresh-$(Get-Date -Format yyyyMMddHHmmss)"
    Write-Output "== Refresh the index: job $job"
    kubectl --context $Context -n $Namespace create job --from=cronjob/refresh-index $job
    if ($LASTEXITCODE -eq 0) {
        kubectl --context $Context -n $Namespace wait --for=condition=complete "job/$job" --timeout=15m
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Output "::warning::index refresh job $job did not complete; run it again by hand: kubectl -n $Namespace create job --from=cronjob/refresh-index <name>"
    }
}
if ($Overlay -eq "production" -and -not $NoTag) {
    Invoke-Native "Tag bundle $BundleVersion as production" {
        & $Python services/models/production_tag.py --set $BundleVersion
    }
}
Write-Output "Deployed bundle $BundleVersion ($Image) to $Overlay ($Namespace)."
