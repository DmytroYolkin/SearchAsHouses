"""Every azureml/components/*/component.yml loads with the Azure ML SDK (no Azure calls)."""

from pathlib import Path

import pytest

pytest.importorskip("azure.ai.ml")  # skip where the setup requirements are not installed
from azure.ai.ml import load_component  # noqa: E402

COMPONENTS = Path(__file__).resolve().parents[2] / "azureml" / "components"
SPECS = sorted(COMPONENTS.glob("*/component.yml"))


@pytest.mark.parametrize("spec", SPECS, ids=[p.parent.name for p in SPECS])
def test_component_spec_loads_and_matches_its_folder(spec):
    component = load_component(source=spec)  # fails on YAML or schema errors
    assert component.name == spec.parent.name
    assert (spec.parent / "src").is_dir()
    # A parallel component (translate_nl_fr #36, embed_images #76) keeps its environment in its
    # task, and each has its own environment so train-cpu (and the step reuse) stays unchanged.
    parallel = component.type == "parallel"
    environment = component.task.environment if parallel else component.environment
    # The SDK stores "azureml:train-cpu:1" without its "azureml:" prefix.
    own = {"translate_nl_fr": "translate-cpu:1", "embed_images": "embed-cpu:1"}
    expected = own.get(spec.parent.name, "train-cpu:1")
    assert str(environment).removeprefix("azureml:") == expected
