"""Checks of the Kubernetes manifests: torch threads (#143), index volume (#51), postgres (#54)."""

from pathlib import Path

import pytest
import yaml

BASE = Path(__file__).resolve().parents[2] / "k8s" / "base"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")


def container(file: str) -> dict:
    deployment = next(d for d in yaml.safe_load_all((BASE / file).read_text(encoding="utf-8"))
                      if d and d["kind"] == "Deployment")
    return deployment["spec"]["template"]["spec"]["containers"][0]


@pytest.mark.parametrize("file", ["models.yaml", "llm-guard.yaml"])
def test_torch_threads_match_the_cpu_limit(file):
    # PyTorch starts one thread per CPU it sees (all 32 host cores in k3d); in a pod limited to
    # 2 CPUs that causes heavy CPU throttling (#143).
    spec = container(file)
    limit = str(spec["resources"]["limits"]["cpu"])
    env = {e["name"]: str(e["value"]) for e in spec.get("env", [])}
    for name in THREAD_VARS:
        assert env.get(name) == limit, f"{file}: {name} should be {limit}"


def deployment(file: str) -> dict:
    return next(d for d in yaml.safe_load_all((BASE / file).read_text(encoding="utf-8"))
                if d and d["kind"] == "Deployment")


def test_the_index_lives_on_the_persistent_volume():
    pvc = yaml.safe_load((BASE / "index-pvc.yaml").read_text(encoding="utf-8"))
    assert pvc["kind"] == "PersistentVolumeClaim" and pvc["metadata"]["name"] == "models-index"
    pod = deployment("models.yaml")["spec"]["template"]["spec"]
    assert pod["volumes"] == [{"name": "index",
                               "persistentVolumeClaim": {"claimName": "models-index"}}]
    env = {e["name"]: e["value"] for e in pod["containers"][0]["env"]}
    assert env["INDEX_PATH"] == "/data/index"
    copy = pod["initContainers"][0]
    assert copy["image"] == pod["containers"][0]["image"]  # the index of the same bundle
    assert "BUNDLE_VERSION.txt" in copy["args"][0]  # copies only when the version differs


def test_postgres_keeps_its_data_and_its_password_out_of_git():
    text = (BASE / "postgres.yaml").read_text(encoding="utf-8")
    docs = [d for d in yaml.safe_load_all(text) if d]
    service = next(d for d in docs if d["kind"] == "Service")
    stateful = next(d for d in docs if d["kind"] == "StatefulSet")
    assert service["spec"]["clusterIP"] == "None"  # headless
    assert stateful["spec"]["volumeClaimTemplates"][0]["metadata"]["name"] == "data"
    container = stateful["spec"]["template"]["spec"]["containers"][0]
    assert container["envFrom"] == [{"secretRef": {"name": "postgres-secrets"}}]
    assert "PASSWORD" not in str(container.get("env", []))  # no password in the manifest


def test_refresh_index_writes_the_volume_of_the_models_pod():
    # #66: the CronJob runs the models image (same matcher) on the index volume, never twice at
    # once, after ingest.yml on Friday, with the read-only SAS from a Secret (not in git).
    cron = yaml.safe_load((BASE / "refresh-index.yaml").read_text(encoding="utf-8"))
    assert cron["kind"] == "CronJob" and cron["spec"]["schedule"].endswith(" 5")
    assert cron["spec"]["concurrencyPolicy"] == "Forbid"
    pod = cron["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    models = deployment("models.yaml")["spec"]["template"]["spec"]
    assert pod["volumes"] == models["volumes"]
    job = pod["containers"][0]
    assert job["image"] == models["containers"][0]["image"]
    assert {"secretRef": {"name": "alerts-reader"}} in job["envFrom"]
    env = {e["name"]: str(e["value"]) for e in job["env"]}
    assert env["INDEX_PATH"] == "/data/index"
    assert all(env[name] == str(job["resources"]["limits"]["cpu"]) for name in THREAD_VARS)
    assert "refresh-index.yaml" in (BASE / "kustomization.yaml").read_text(encoding="utf-8")
