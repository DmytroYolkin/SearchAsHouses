# Start the self-hosted GitHub Actions runner (issue #57) for as long as this window is open.
# The runner is installed outside the repo (default: $HOME\actions-runner, labels self-hosted, k8s)
# and is NOT a Windows service on purpose: the repo is public, so the runner is only online while
# a deploy (deploy.yml, #58) or the runner check (runner-check.yml) needs it. Stop it with Ctrl+C.
# Needs Docker Desktop and the k3d cluster `searchashouses` running (kubectl context
# k3d-searchashouses).
# Run: powershell -File searchashouses/k8s/start_runner.ps1 [-RunnerDir <folder>]
param([string]$RunnerDir = "$HOME\actions-runner")

if (-not (Test-Path "$RunnerDir\run.cmd")) {
    throw "No runner in $RunnerDir (install it first, see searchashouses/k8s/README.md)"
}
kubectl --context k3d-searchashouses get nodes
if (-not $?) { throw "The k3d cluster is not reachable: start Docker Desktop and the cluster first" }
& "$RunnerDir\run.cmd"
