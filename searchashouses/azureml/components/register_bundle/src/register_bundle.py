"""register_bundle (#29): puts matcher, FAISS index and hazard classifier in one folder and
registers it as the model `searchashouses-bundle`, tagged so every version can be traced.

Tags: the data asset versions, the git commit of the code, the deploy flag and the verdict
threshold of evaluate (the gateway needs the threshold), plus the headline metrics.

Re-ranker (#70): the optional input `reranker` (train_reranker output: cross_encoder/,
reranker_config.json, metrics.json) is copied to reranker/; bundle.json then lists it in
`parts` and the tags get reranker=true and its test recall@1/@10. Without it the bundle is as
before (models service: plain cosine order).

Registration uses MLflow's classic registry calls (create_registered_model + create_model_version).
The train-cpu image has no Azure ML SDK, and MLflow 3's register_model() calls a "logged models"
API that Azure ML does not support (HTTP 404, found in the #29 spike).
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

MODEL_NAME = "searchashouses-bundle"
PARTS = ("matcher", "index", "hazard")  # sub-folders every bundle has
OPTIONAL_PARTS = ("reranker",)  # #70: in the bundle only when the pipeline passes it
HEADLINE = ("matcher_recall_at_10", "matcher_precision", "matcher_false_flags_per_1000",
            "hazard_macro_f1", "tfidf_macro_f1", "hazard_views_gap_points")


def build_tags(data_versions: dict, git_commit: str, deploy: dict, metrics: dict) -> dict:
    """All tags as strings (Azure ML tags are text). Raises ValueError on a missing piece."""
    if not re.fullmatch(r"[0-9a-f]{7,40}", git_commit or ""):
        raise ValueError(f"git_commit must be a 7-40 character hex hash, got {git_commit!r}")
    if not data_versions or not all(data_versions.values()):
        raise ValueError(f"every data asset needs a version, got {data_versions}")
    tags = {f"{name}_version": str(version) for name, version in data_versions.items()}
    tags["git_commit"] = git_commit
    tags["deploy_flag"] = "true" if deploy["deploy"] else "false"
    tags["verdict_threshold"] = f"{deploy['verdict_threshold']:.4f}"
    for key in HEADLINE:
        if metrics.get(key) is not None:
            tags[key] = f"{metrics[key]:.4f}"
    return tags


def reranker_tags(folder: Path | None) -> dict:
    """reranker=true + the re-ranker's test recall from its metrics.json (#70); {} without it."""
    if folder is None:
        return {}
    tags = {"reranker": "true"}
    metrics_file = folder / "metrics.json"
    metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
    for k in (1, 10):
        value = metrics.get(f"test_reranker_recall_at_{k}")
        if value is not None:
            tags[f"reranker_recall_at_{k}"] = f"{value:.4f}"
    return tags


def assemble(parts: dict, report: Path, folder: Path, tags: dict) -> Path:
    """Copy the parts and the evaluate report into one folder with a manifest (bundle.json).

    parts: every name of PARTS, and a name of OPTIONAL_PARTS only when it is given (not None).
    """
    folder.mkdir(parents=True, exist_ok=True)
    names = list(PARTS) + [name for name in OPTIONAL_PARTS if parts.get(name) is not None]
    for name in names:
        shutil.copytree(parts[name], folder / name, dirs_exist_ok=True)
    for file in ("metrics.json", "deploy.json"):
        shutil.copy2(report / file, folder / file)
    manifest = {"model_name": MODEL_NAME, "parts": names, "tags": tags}
    (folder / "bundle.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return folder


def register(folder: Path, tags: dict, name: str = MODEL_NAME) -> str:
    """Upload the folder as run artifacts and register it as a new model version (Azure ML)."""
    import mlflow
    from mlflow import MlflowClient

    client = MlflowClient()
    with mlflow.start_run() as run:  # inside an Azure ML job: the job's own run
        mlflow.log_artifacts(str(folder), artifact_path="bundle")
        try:
            client.create_registered_model(name)
        except Exception:  # the model name exists already: only a new version is needed
            pass
        version = client.create_model_version(name, source=f"{run.info.artifact_uri}/bundle",
                                              run_id=run.info.run_id, tags=tags)
    return version.version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for part in PARTS:
        parser.add_argument(f"--{part}", required=True, help=f"{part} output folder")
    parser.add_argument("--reranker", help="train_reranker output folder (optional, #70)")
    parser.add_argument("--report", required=True, help="evaluate report folder")
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--alerts-version", required=True, help="safetygate_alerts version")
    parser.add_argument("--listings-version", required=True, help="abo_listings version")
    parser.add_argument("--bundle", required=True, help="output folder")
    args = parser.parse_args()

    report = Path(args.report)
    tags = build_tags({"safetygate_alerts": args.alerts_version,
                       "abo_listings": args.listings_version}, args.git_commit,
                      json.loads((report / "deploy.json").read_text(encoding="utf-8")),
                      json.loads((report / "metrics.json").read_text(encoding="utf-8")))
    reranker = Path(args.reranker) if args.reranker else None
    tags.update(reranker_tags(reranker))
    parts = {part: Path(getattr(args, part)) for part in PARTS} | {"reranker": reranker}
    folder = assemble(parts, report, Path(args.bundle), tags)
    print("bundle tags:", json.dumps(tags))
    if os.environ.get("MLFLOW_TRACKING_URI"):  # only inside Azure ML
        print(f"registered {MODEL_NAME} version {register(folder, tags)}")


if __name__ == "__main__":
    main()
