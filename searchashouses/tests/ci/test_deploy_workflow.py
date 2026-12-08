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
    checkout = next(s for s in WORKFLOW["jobs"]["deploy"]["steps"]
                    if s.get("uses", "").startswith("actions/checkout"))
    assert checkout.get("with", {}).get("fetch-depth") == 0  # git log needs the history
