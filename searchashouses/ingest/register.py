"""Upload a local pull to an Azure ML datastore and register it as a data asset (#14, #16).

Run from searchashouses/:
  python ingest/register.py                  Safety Gate alerts  -> safetygate_alerts
  python ingest/register.py abo_listings     ABO listings        -> abo_listings
  python ingest/register.py abo_photos       ABO photo subset    -> abo_photos
  python ingest/register.py officer_feedback officer decisions (export_feedback.py, #67)
                                             -> officer_feedback
  python ingest/register.py handwritten_test hand-written test listings of data/samples/
                                             handwritten/ (#34, #35) -> handwritten_test
  add --pull-date 2026-11-27 to pick a pull folder instead of the newest one
  python ingest/register.py --fetch-base ../base.jsonl
                                             download alerts.jsonl of the newest safetygate_alerts
                                             version and print since=<its last alert date> (#65)
Needs `az login`, the filled .env and the packages in azureml/setup/requirements.txt.

Every new pull becomes the next version of its data asset (1, 2, ...). A pull that is
already registered is not registered a second time, and a weekly Safety Gate pull without new
alerts (pull.json: new_alerts 0, #65) is not registered at all. An officer_feedback export
whose last decision is already in the newest version is not registered either (#67).
The hand-written listings live in git; register.py first copies them into
data/raw/handwritten/<date>-<content hash>/ and skips them when the newest version has the same
content (#35).
"""

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from azure.ai.ml import MLClient
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import Data
from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import ContainerClient

PROJECT_DIR = Path(__file__).resolve().parents[1]  # searchashouses/
sys.path.insert(0, str(PROJECT_DIR / "azureml" / "setup"))
from azure_config import get_ml_client  # noqa: E402  (same .env settings as the setup scripts)

RAW_DIR = PROJECT_DIR / "data" / "raw"
HANDWRITTEN_DIR = PROJECT_DIR / "data" / "samples" / "handwritten"  # #34, #35
BLOCK_BYTES = 4 * 1024 * 1024
SAFETYGATE_SOURCE = (
    "Safety Gate weekly report XML (data.europa.eu dataset rapex-rapid-alert-system-non-food)"
)
SAFETYGATE_CREDIT = (
    "Source: Safety Gate, the EU rapid alert system for dangerous non-food products "
    "(European Commission), weekly report XML, CC0 1.0."
)
ABO_CREDIT = (
    "Source: Amazon Berkeley Objects (ABO) dataset, CC BY 4.0. Credit for the data: "
    "Amazon.com; dataset by J. Collins et al., CVPR 2022."
)


def summarize_alerts(pull_dir: Path) -> dict[str, str]:
    """Tags for a Safety Gate pull. Azure ML tags are strings."""
    with open(pull_dir / "alerts.jsonl", encoding="utf-8") as f:
        alerts = [json.loads(line) for line in f]
    dates = sorted(a["publication_date"] for a in alerts if a["publication_date"])
    tags = {
        "pull_date": pull_dir.name,
        "alerts": str(len(alerts)),
        "unique_alert_ids": str(len({a["alert_id"] for a in alerts})),
        "weekly_reports": str(len(list((pull_dir / "reports").glob("*.xml")))),
        "first_alert_date": dates[0] if dates else "",
        "last_alert_date": dates[-1] if dates else "",
        "source": SAFETYGATE_SOURCE,
        "licence": "CC0-1.0",
    }
    pull = pull_dir / "pull.json"  # written by safetygate.py; new_alerts only with --base (#65)
    if pull.exists():
        summary = json.loads(pull.read_text(encoding="utf-8"))
        if "new_alerts" in summary:
            tags["new_alerts"] = str(summary["new_alerts"])
    return tags


def summarize_listings(pull_dir: Path) -> dict[str, str]:
    """Tags for the ABO listings: counts and how many listings have an en/nl/fr title."""
    with open(pull_dir / "listings.jsonl", encoding="utf-8") as f:
        listings = [json.loads(line) for line in f]

    def with_title(prefix: str) -> str:
        return str(sum(any(t.startswith(prefix + "_") for t in x["titles"]) for x in listings))

    return {
        "pull_date": pull_dir.name,
        "listings": str(len(listings)),
        "products": str(len({x["item_id"] for x in listings})),
        "titles_en": with_title("en"),
        "titles_nl": with_title("nl"),
        "titles_fr": with_title("fr"),
        "source": "Amazon Berkeley Objects listings (amazon-berkeley-objects.s3.amazonaws.com)",
        "licence": "CC-BY-4.0",
    }


def summarize_feedback(pull_dir: Path) -> dict[str, str]:
    """Tags for an officer decision export (export.json written by export_feedback.py)."""
    info = json.loads((pull_dir / "export.json").read_text(encoding="utf-8"))
    keys = ("decisions", "confirmed_match", "not_a_match", "needs_more_info", "screenings",
            "last_decision_id")
    return {"pull_date": pull_dir.name, **{k: str(info[k]) for k in keys},
            "bundle_versions": ",".join(info["bundle_versions"]),
            "exported_at": info["exported_at"]}


def summarize_photos(pull_dir: Path) -> dict[str, str]:
    """Tags for the ABO photo subset. Stops when photos of the list are not downloaded."""
    with open(pull_dir / "photo_subset.csv", encoding="utf-8") as f:
        photos = list(csv.DictReader(f))
    paths = {p["path"] for p in photos}
    missing = [p for p in paths if not (pull_dir / "images" / p).exists()]
    if missing:
        hint = "run: python ingest/abo.py --download-photos"
        raise SystemExit(f"{len(missing)} photos are not downloaded yet; {hint}")
    return {
        "pull_date": pull_dir.name,
        "products": str(len(photos)),
        "image_files": str(len(paths)),
        "source": "Amazon Berkeley Objects small images (max 256 px)",
        "licence": "CC-BY-4.0",
    }


def content_hash(texts: list[str]) -> str:
    """Short SHA-256 of the listing files' text: the same listings give the same hash."""
    return hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()[:16]


def snapshot_samples(samples: Path, target_root: Path, day: str) -> Path:
    """Copy the git sample files (*.jsonl + README.md) into <target_root>/<day>-<hash>/.

    Line endings become LF (a Windows checkout has CRLF), so the hash and the uploaded files are
    the same on every machine. The hash in the folder name means that changed listings never
    overwrite the folder of an earlier version.
    """
    files = [*sorted(samples.glob("*.jsonl")), samples / "README.md"]
    texts = {p.name: p.read_text(encoding="utf-8").replace("\r\n", "\n") for p in files}
    digest = content_hash([texts[n] for n in sorted(texts) if n.endswith(".jsonl")])
    pull_dir = target_root / f"{day}-{digest[:8]}"
    pull_dir.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (pull_dir / name).write_bytes(text.encode("utf-8"))
    return pull_dir


def summarize_handwritten(pull_dir: Path) -> dict[str, str]:
    """Tags for a snapshot of the hand-written listings: counts per language + content hash."""
    files = sorted(pull_dir.glob("*.jsonl"))
    texts = [f.read_text(encoding="utf-8") for f in files]
    rows = {f.stem: [json.loads(line) for line in t.splitlines() if line.strip()]
            for f, t in zip(files, texts)}
    tags = {"pull_date": pull_dir.name,
            "listings": str(sum(len(r) for r in rows.values())),
            "alerts": str(len({x["alert_id"] for r in rows.values() for x in r})),
            "languages": ",".join(rows),
            "content_sha": content_hash(texts),
            "source": "data/samples/handwritten (written test listings, #34, #35)"}
    tags.update({f"listings_{lang}": str(len(r)) for lang, r in rows.items()})
    return tags


@dataclass(frozen=True)
class Source:
    asset: str  # data asset name
    datastore: str  # target datastore (#10, #16)
    folder: str  # local folder in data/raw/ and blob folder in the datastore
    patterns: tuple[str, ...]  # which files of a pull to upload; the first one must exist
    summarize: Callable[[Path], dict[str, str]]
    about: str  # description; {tag} placeholders are filled from the tags
    unchanged_tag: str | None = None  # skip a pull whose tag equals the newest version's (#67)
    samples: Path | None = None  # files in git: snapshot them instead of reading data/raw (#35)


SOURCES = {
    "safetygate": Source(
        "safetygate_alerts", "alerts", "safetygate",
        ("alerts.jsonl", "list.xml", "reports/*.xml", "pull.json"),
        summarize_alerts,
        "Safety Gate alerts pulled on {pull_date}: {alerts} alerts in alerts.jsonl (one record "
        "per alert); list.xml and reports/ hold the raw XML of the {weekly_reports} weekly "
        "reports downloaded in this pull. "
        + SAFETYGATE_CREDIT,
    ),
    "abo_listings": Source(
        "abo_listings", "listings", "abo", ("listings.jsonl",),
        summarize_listings,
        "ABO product listings pulled on {pull_date}: {listings} listings of {products} products "
        "(listings.jsonl, one flat record per listing; a listing is item_id + domain_name). "
        + ABO_CREDIT,
    ),
    "abo_photos": Source(
        "abo_photos", "images", "abo", ("photo_subset.csv", "images/**/*.jpg"),
        summarize_photos,
        "ABO photo subset of {pull_date}: one small main photo for each of {products} products "
        "({image_files} image files in images/, listed in photo_subset.csv). " + ABO_CREDIT,
    ),
    "officer_feedback": Source(
        "officer_feedback", "listings", "officer_feedback", ("decisions.jsonl", "export.json"),
        summarize_feedback,
        "Officer decisions exported on {pull_date} from the gateway database: {decisions} "
        "decisions ({confirmed_match} confirmed, {not_a_match} not a match, {needs_more_info} "
        "need more info) on {screenings} screenings of bundles {bundle_versions}; IDs, scores "
        "and decisions only (no listing text, no officer comments).",
        unchanged_tag="last_decision_id",
    ),
    "handwritten_test": Source(
        "handwritten_test", "listings", "handwritten", ("nl.jsonl", "fr.jsonl", "README.md"),
        summarize_handwritten,
        "Hand-written test listings, snapshot {pull_date} of data/samples/handwritten: "
        "{listings} BelBazaar-style listings in {languages}, each written from one Safety Gate "
        "test alert (alert_id = the right answer). Alert data: Safety Gate, CC0 1.0; brand "
        "names belong to their rightholders.",
        unchanged_tag="content_sha",
        samples=HANDWRITTEN_DIR,
    ),
}


def next_version(existing: list[str]) -> str:
    """The next whole-number version; "1" when the asset has no versions yet."""
    numbers = [int(v) for v in existing if v.isdigit()]
    return str(max(numbers, default=0) + 1)


def files_to_upload(pull_dir: Path, patterns: tuple[str, ...]) -> list[Path]:
    """The files of a pull that match the patterns, each once, in a fixed order."""
    return sorted({p for pattern in patterns for p in pull_dir.glob(pattern) if p.is_file()})


def existing_versions(ml_client: MLClient, asset: str) -> list[Data]:
    try:
        return list(ml_client.data.list(name=asset))
    except ResourceNotFoundError:  # the asset does not exist yet
        return []


def newest(versions: list[Data]) -> Data | None:
    """The version with the highest whole number (None when there is none)."""
    numbered = [v for v in versions if str(v.version).isdigit()]
    return max(numbered, key=lambda v: int(v.version), default=None)


def container_client(ml_client: MLClient, datastore: str) -> ContainerClient:
    """A client for the datastore's blob container.

    Asking for the datastore's secrets returns a short-lived SAS token (a limited, expiring
    permission), not the storage account key. It is used in memory only, never printed.
    """
    store = ml_client.datastores.get(datastore, include_secrets=True)
    secret = getattr(store.credentials, "sas_token", None) or store.credentials.account_key
    return ContainerClient(
        account_url=f"https://{store.account_name}.blob.{store.endpoint}",
        container_name=store.container_name,
        credential=secret,
        # Upload bigger files in 4 MB blocks: a network hiccup then only repeats one block.
        max_single_put_size=BLOCK_BYTES,
        max_block_size=BLOCK_BYTES,
    )


def fetch_base(ml_client: MLClient, source: Source, target: Path) -> Data:
    """Download alerts.jsonl of the newest version to `target` (the base of a weekly pull)."""
    asset = newest(existing_versions(ml_client, source.asset))
    if asset is None:
        raise SystemExit(f"{source.asset} has no version yet: run a full pull first")
    folder = asset.path.split("/paths/", 1)[1].rstrip("/")  # e.g. safetygate/2026-11-26
    blob = container_client(ml_client, source.datastore).download_blob(f"{folder}/alerts.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(blob.readall())
    return asset


def upload(files: list[Path], pull_dir: Path, folder: str, container: ContainerClient) -> None:
    """Upload the files to <folder>/<pull date>/... in the container, 8 at a time."""

    def upload_one(path: Path) -> None:
        blob_name = f"{folder}/{pull_dir.name}/{path.relative_to(pull_dir).as_posix()}"
        with open(path, "rb") as f:
            container.upload_blob(blob_name, f, overwrite=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for done, _ in enumerate(pool.map(upload_one, files), 1):
            if done == 1 or done % 500 == 0 or done == len(files):
                print(f"  uploaded {done}/{len(files)} files")


def main() -> None:
    parser = argparse.ArgumentParser(description="Register a local pull as an Azure ML data asset.")
    parser.add_argument("source", nargs="?", default="safetygate", choices=sorted(SOURCES))
    parser.add_argument("--pull-date", help="pull folder name (default: the newest pull)")
    parser.add_argument("--fetch-base", type=Path, metavar="FILE",
                        help="only download alerts.jsonl of the newest version (#65)")
    args = parser.parse_args()
    source = SOURCES[args.source]

    if args.fetch_base:
        asset = fetch_base(get_ml_client(), source, args.fetch_base)
        print(f"base = {source.asset} version {asset.version} "
              f"({asset.tags.get('alerts')} alerts, pulled {asset.tags.get('pull_date')})")
        print(f"since={asset.tags['last_alert_date']}")  # read by ingest.yml
        return

    pulls = RAW_DIR / source.folder
    if source.samples:  # files in git (#35): today's snapshot is the pull
        today = datetime.now(UTC).date().isoformat()
        pull_dir = snapshot_samples(source.samples, pulls, today)
    elif args.pull_date:
        pull_dir = pulls / args.pull_date
    else:  # ISO folder names sort by date, so max() is the newest pull with the main file
        ready = [p for p in pulls.iterdir() if (p / source.patterns[0]).exists()]
        pull_dir = max(ready, default=None)
    if pull_dir is None or not (pull_dir / source.patterns[0]).exists():
        raise SystemExit(f"no {source.patterns[0]} in {pulls}; run the ingest script first")
    tags = source.summarize(pull_dir)
    if tags.get("new_alerts") == "0":
        print(f"no new alerts in pull {pull_dir.name}: nothing registered")
        return

    ml_client = get_ml_client()
    versions = existing_versions(ml_client, source.asset)
    for asset in versions:
        if (asset.tags or {}).get("pull_date") == pull_dir.name:
            print(f"pull {pull_dir.name} is already {source.asset} version {asset.version}")
            return

    newest_version = newest(versions)
    if source.unchanged_tag and newest_version is not None and \
            (newest_version.tags or {}).get(source.unchanged_tag) == tags[source.unchanged_tag]:
        print(f"no change since {source.asset} version {newest_version.version} "
              f"({source.unchanged_tag} {tags[source.unchanged_tag]}): nothing registered")
        return

    container = container_client(ml_client, source.datastore)
    files = files_to_upload(pull_dir, source.patterns)
    upload(files, pull_dir, source.folder, container)

    version = next_version([a.version for a in versions])
    data = Data(
        name=source.asset,
        version=version,
        type=AssetTypes.URI_FOLDER,
        path=f"azureml://datastores/{source.datastore}/paths/{source.folder}/{pull_dir.name}/",
        description=source.about.format(**tags),
        tags=tags,
    )
    ml_client.data.create_or_update(data)
    print(f"{source.asset} version {version}: {len(files)} files")


if __name__ == "__main__":
    main()
