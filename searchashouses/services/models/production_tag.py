"""Which searchashouses-bundle runs in the cluster: the registry tag stage=production (#59).

deploy.ps1 (#58) sets it after a good smoke test; train.yml reads it, so evaluate can compare a
new bundle with the one in production (the deploy flag). Exactly one version has the tag.

Run from searchashouses/ (needs the Azure ML setup packages and an az login):
    python services/models/production_tag.py            # print the production version
    python services/models/production_tag.py --set 5    # move the tag to version 5
"""

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "azureml" / "setup"))
from azure_config import get_ml_client  # noqa: E402

MODEL_NAME = "searchashouses-bundle"
TAG, VALUE = "stage", "production"


def production_versions(models) -> list[str]:
    """Versions that carry stage=production (normally one)."""
    return [m.version for m in models if (m.tags or {}).get(TAG) == VALUE]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", dest="version", help="give this version the production tag")
    args = parser.parse_args()

    client = get_ml_client()
    current = production_versions(client.models.list(name=MODEL_NAME))
    if not args.version:
        print(current[0] if current else "none")
        return

    # Tags of a registered model version can change (its files cannot): get it, edit, save it.
    model = client.models.get(name=MODEL_NAME, version=args.version)
    model.tags[TAG] = VALUE
    client.models.create_or_update(model)
    for version in current:
        if version != args.version:
            old = client.models.get(name=MODEL_NAME, version=version)
            old.tags.pop(TAG, None)
            client.models.create_or_update(old)
    print(f"{MODEL_NAME} {args.version} is production (was: {', '.join(current) or 'none'})")


if __name__ == "__main__":
    main()
