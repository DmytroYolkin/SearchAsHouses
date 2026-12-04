"""Fail when an Azure ML component has no unit test (issue #33). Standard library only.

Every folder searchashouses/azureml/components/<name>/ that contains a component.yml must have
searchashouses/tests/components/test_<name>.py. Folders without a component.yml (not built yet)
are skipped. Usage: python .github/scripts/check_component_tests.py [repo root]
"""

import sys
from pathlib import Path


def missing_tests(root: Path) -> list[str]:
    """Names of the components that have a component.yml but no test file."""
    components = root / "searchashouses" / "azureml" / "components"
    tests = root / "searchashouses" / "tests" / "components"
    return sorted(spec.parent.name for spec in components.glob("*/component.yml")
                  if not (tests / f"test_{spec.parent.name}.py").is_file())


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    missing = missing_tests(root)
    for name in missing:
        print(f"::error::component '{name}' has no unit test: "
              f"add searchashouses/tests/components/test_{name}.py")
    if not missing:
        count = len(list((root / "searchashouses/azureml/components").glob("*/component.yml")))
        print(f"every component has a unit test ({count} components)")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
