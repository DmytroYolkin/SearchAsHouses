"""Unit test for the CI rule 'every component has a unit test' (#33)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # repo root
spec = importlib.util.spec_from_file_location(
    "check_component_tests", ROOT / ".github" / "scripts" / "check_component_tests.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_a_component_without_a_test_is_reported(tmp_path):
    components = tmp_path / "searchashouses" / "azureml" / "components"
    tests = tmp_path / "searchashouses" / "tests" / "components"
    for name in ("tested", "untested", "not_built_yet"):
        (components / name).mkdir(parents=True)
    (components / "tested" / "component.yml").write_text("name: tested")
    (components / "untested" / "component.yml").write_text("name: untested")
    tests.mkdir(parents=True)
    (tests / "test_tested.py").write_text("")
    assert check.missing_tests(tmp_path) == ["untested"]  # no component.yml: not checked


def test_the_repository_passes():
    assert check.missing_tests(ROOT) == []
