"""Checks of deploy.yml and k8s/deploy.ps1: the models base image is not a fixed old one (#170)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_FILE = ROOT / ".github" / "workflows" / "deploy.yml"
WORKFLOW = yaml.safe_load(WORKFLOW_FILE.read_text(encoding="utf-8"))
SCRIPT = (ROOT / "searchashouses" / "k8s" / "deploy.ps1").read_text(encoding="utf-8")


def test_without_a_base_tag_the_newest_base_image_from_main_is_used():
    # #170: train.yml starts deploy.yml with only bundle_version (#59), so a fixed default tag
    # shipped the models code of 2026-12-05 with every new bundle.
    inputs = WORKFLOW[True]["workflow_dispatch"]["inputs"]
    assert inputs["base_tag"].get("default", "") == ""
    assert '[string]$BaseImage = ""' in SCRIPT
    assert "git log --first-parent" in SCRIPT  # newest commit that changed the base image
    assert "docker manifest inspect" in SCRIPT  # ... and that images.yml pushed to GHCR
    checkout = next(s for s in WORKFLOW["jobs"]["staging"]["steps"]
                    if s.get("uses", "").startswith("actions/checkout"))
    assert checkout.get("with", {}).get("fetch-depth") == 0  # git log needs the history


def test_production_follows_staging_after_an_approval():
    # #60: staging first; production waits for the reviewer of the GitHub environment
    # "production"; the registry tag moves only after production passed its smoke test.
    jobs = WORKFLOW["jobs"]
    assert jobs["staging"]["environment"] == "azure-ml"
    assert jobs["production"]["needs"] == "staging"
    assert jobs["production"]["environment"] == "production"
    assert jobs["production-tag"]["needs"] == "production"
    runs = {name: " ".join(s.get("run", "") for s in job["steps"]) for name, job in jobs.items()}
    assert "-Overlay staging" in runs["staging"]
    assert "-Overlay production" in runs["production"] and "-ImageReady" in runs["production"]
    assert "-NoTag" in runs["production"] and "production_tag.py --set" in runs["production-tag"]
    assert "secrets." not in str(jobs["production"])  # no Azure login in the approved job


def test_staging_and_production_are_separate_namespaces():
    overlays = ROOT / "searchashouses" / "k8s" / "overlays"
    staging = yaml.safe_load((overlays / "staging" / "kustomization.yaml").read_text("utf-8"))
    production = yaml.safe_load((overlays / "production" / "kustomization.yaml").read_text("utf-8"))
    assert staging["namespace"] == "searchashouses-staging"
    assert production["namespace"] == "searchashouses"  # keeps the volumes used since #49
    assert "Ingress" in str(staging["patches"])  # port 8080 stays production's
    assert '"searchashouses-staging"' in SCRIPT
