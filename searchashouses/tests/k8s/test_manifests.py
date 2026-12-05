"""Checks of the Kubernetes manifests (#143): PyTorch must use as many threads as its CPU limit."""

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
