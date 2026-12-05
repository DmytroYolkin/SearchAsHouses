"""Download a registered searchashouses-bundle into services/models/bundle/ for the image (#39).

Run from searchashouses/ (needs the Azure ML setup packages and an az login):
    python services/models/fetch_bundle.py --version 2
The folder is git-ignored. The Dockerfile copies it into the image and BUNDLE_VERSION.txt tells
the image which registry version it holds.
"""

import argparse
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "azureml" / "setup"))
from azure_config import get_ml_client  # noqa: E402

MODEL_NAME = "searchashouses-bundle"


def find_bundle_root(folder: Path) -> Path:
    """The download nests the files a few folders deep; the bundle root holds bundle.json."""
    manifests = list(folder.rglob("bundle.json"))
    if len(manifests) != 1:
        raise SystemExit(f"expected one bundle.json in the download, found {len(manifests)}")
    return manifests[0].parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="registry version, e.g. 2")
    parser.add_argument("--target", default=str(HERE / "bundle"))
    args = parser.parse_args()

    target = Path(args.target)
    with tempfile.TemporaryDirectory() as tmp:
        get_ml_client().models.download(name=MODEL_NAME, version=args.version, download_path=tmp)
        root = find_bundle_root(Path(tmp))
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(root, target)
    (target / "BUNDLE_VERSION.txt").write_text(args.version, encoding="utf-8")
    size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / 1e6
    print(f"{MODEL_NAME} version {args.version} -> {target} ({size:.0f} MB)")


if __name__ == "__main__":
    main()
