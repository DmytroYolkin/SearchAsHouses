"""Weekly index refresh (#66): add new Safety Gate alerts to the FAISS index, without retraining.

Runs in the refresh-index CronJob (k8s/base/refresh-index.yaml) on Friday evening, after
ingest.yml (#65) has registered the newest safetygate_alerts version:
  1. read alerts.jsonl of the newest pull folder in the `alerts` container (safetygate/<date>/)
     with a read-only SAS token (Secret alerts-reader, made by k8s/create_alerts_secret.sh);
  2. clean them with the same code as the training pipeline (validate_alerts) and make the same
     alert text (build_pairs) and index references (build_index);
  3. encode only the alerts that are not in the index yet, with the bundle's own matcher;
  4. write the index on the PersistentVolume (references first, then the vectors, then
     index_info.json, each by rename), and ask the models service to load it (POST /reload-index).

The index on the volume must belong to the bundle in the image: a vector of another matcher
would be meaningless. A new bundle brings a fresh index (init container in models.yaml, #51).

Run: python -m models_service.refresh   (env: ALERTS_CONTAINER_URL, ALERTS_SAS, INDEX_PATH,
     BUNDLE_PATH, MODELS_URL)
"""

import json
import os
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

HERE = Path(__file__).resolve().parent
# The pipeline code: copied into the image (Dockerfile), or the repo folders when run locally.
for folder in [HERE.parent / "components"] + [  # .parent of / is /, so this works in the image
        HERE.parent.parent.parent / "azureml" / "components" / name / "src"
        for name in ("validate_alerts", "build_pairs", "build_index")]:
    if folder.is_dir():
        sys.path.insert(0, str(folder))

from build_index import make_references  # noqa: E402
from build_pairs import alert_text, origin_pattern  # noqa: E402
from validate_alerts import clean_alerts  # noqa: E402

PREFIX = "safetygate/"  # pull folders of ingest/register.py: safetygate/<pull date>/


def blob_url(container_url: str, sas: str, name: str = "", **query) -> str:
    params = urllib.parse.urlencode(query)
    return f"{container_url.rstrip('/')}/{name}?{params + '&' if params else ''}{sas.lstrip('?')}"


def pull_folders(list_xml: str) -> list[str]:
    """Folder names (BlobPrefix) of a "List Blobs" answer with delimiter /, oldest first."""
    root = ET.fromstring(list_xml)
    return sorted(p.findtext("Name") for p in root.iter("BlobPrefix"))


def download_newest(container_url: str, sas: str) -> tuple[str, list[dict]]:
    """(folder, raw alerts) of the newest pull; a pull date sorts like the version order."""
    url = blob_url(container_url, sas, restype="container", comp="list", prefix=PREFIX,
                   delimiter="/")
    with urllib.request.urlopen(url, timeout=60) as answer:
        folders = pull_folders(answer.read().decode("utf-8"))
    if not folders:
        raise SystemExit(f"no pull folder under {PREFIX} in the alerts container")
    folder = folders[-1].rstrip("/")
    with urllib.request.urlopen(blob_url(container_url, sas, f"{folder}/alerts.jsonl"),
                                timeout=300) as answer:
        lines = answer.read().decode("utf-8").splitlines()
    return folder, [json.loads(line) for line in lines if line.strip()]


def new_alerts(raw_alerts: list[dict], known_ids: set[str]) -> tuple[list[str], list[dict]]:
    """(texts, references) of the alerts that are not in the index yet, as the pipeline makes them.

    The whole snapshot is cleaned, as in validate_alerts: its spelling and grouping rules count
    over all alerts, and the origin pattern needs every origin country (build_pairs).
    """
    cleaned, _ = clean_alerts(raw_alerts)
    countries = {a["country_of_origin"] for a in cleaned if a.get("country_of_origin")}
    pattern = origin_pattern(countries)
    fresh = [a for a in cleaned if a["alert_id"] not in known_ids]
    texts = [alert_text(a, pattern) for a in fresh]
    # The text goes into the reference too (#70): the re-ranker reads it next to the listing.
    documents = [{"alert_id": a["alert_id"], "category": a.get("category"),
                  "risk_types": a.get("risk_types") or [],
                  "publication_date": a.get("publication_date"), "text": text}
                 for a, text in zip(fresh, texts)]
    return texts, make_references(documents, fresh)


def write_by_rename(path: Path, write) -> None:
    """Write to <path>.tmp, then rename: a reader never sees a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def refresh(index_dir: Path, raw_alerts: list[dict], source: str, encode, now=None) -> dict:
    """Add the new alerts to the index in index_dir; returns (and writes) index_info.json."""
    index = faiss.read_index(str(index_dir / "alerts.faiss"))
    with (index_dir / "alerts.jsonl").open(encoding="utf-8") as handle:
        references = [json.loads(line) for line in handle if line.strip()]
    texts, added = new_alerts(raw_alerts, {r["alert_id"] for r in references})
    if texts:
        vectors = np.asarray(encode(texts), dtype="float32")
        faiss.normalize_L2(vectors)  # cosine, like build_index
        index.add(vectors)
        references += added
        # References first: rows beyond the old index are simply never returned until the
        # vectors follow, so a restart in between still serves a working index.
        write_by_rename(index_dir / "alerts.jsonl", lambda p: p.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in references),
            encoding="utf-8"))
        write_by_rename(index_dir / "alerts.faiss", lambda p: faiss.write_index(index, str(p)))
    info = {"refreshed_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
            "source": source, "alerts": index.ntotal, "added": len(added),
            "added_ids": [r["alert_id"] for r in added][:50]}
    write_by_rename(index_dir / "index_info.json",
                    lambda p: p.write_text(json.dumps(info, indent=2), encoding="utf-8"))
    return info


def same_bundle(bundle_dir: Path, index_dir: Path) -> bool:
    """True when the index on the volume was copied from this bundle (BUNDLE_VERSION.txt)."""
    def version(folder):
        path = folder / "BUNDLE_VERSION.txt"
        return path.read_text(encoding="utf-8").strip() if path.exists() else None

    return version(bundle_dir) is not None and version(bundle_dir) == version(index_dir)


def main() -> None:
    bundle_dir = Path(os.environ.get("BUNDLE_PATH", "/bundle"))
    index_dir = Path(os.environ.get("INDEX_PATH", "/data/index"))
    if not same_bundle(bundle_dir, index_dir):
        raise SystemExit("the index on the volume belongs to another bundle: start the models "
                         "pod first (its init container copies the right index)")
    folder, raw = download_newest(os.environ["ALERTS_CONTAINER_URL"], os.environ["ALERTS_SAS"])

    from sentence_transformers import SentenceTransformer  # only here: tests use a fake encoder

    model = SentenceTransformer(str(bundle_dir / "matcher"), device="cpu")
    info = refresh(index_dir, raw, folder,
                   lambda texts: model.encode(texts, batch_size=64, normalize_embeddings=True))
    print(json.dumps({k: v for k, v in info.items() if k != "added_ids"}))

    models_url = os.environ.get("MODELS_URL")
    if models_url:  # the running service loads the new index; else it does so at its next start
        request = urllib.request.Request(f"{models_url}/reload-index", method="POST")
        with urllib.request.urlopen(request, timeout=60) as answer:
            print("models service:", answer.read().decode("utf-8"))


if __name__ == "__main__":
    main()
