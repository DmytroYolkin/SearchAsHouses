"""Unit tests for ingest/register.py: versions, tags, file selection (no Azure calls)."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("azure.ai.ml")  # skip where the setup requirements are not installed
PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "ingest"))
import register  # noqa: E402


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_first_version_is_1():
    assert register.next_version([]) == "1"


def test_next_version_follows_the_highest_number():
    assert register.next_version(["1", "3", "2"]) == "4"
    assert register.next_version(["1", "draft"]) == "2"  # non-numeric versions are ignored


def test_summarize_alerts_counts_alerts_reports_and_dates(tmp_path):
    pull = tmp_path / "2026-11-26"
    (pull / "reports").mkdir(parents=True)
    (pull / "reports" / "Report-2026-46.xml").write_text("<Safety-Gate/>")
    (pull / "reports" / "Report-2026-45.xml").write_text("<Safety-Gate/>")
    write_jsonl(pull / "alerts.jsonl", [
        {"alert_id": "A1", "publication_date": "2026-11-13"},
        {"alert_id": "A2", "publication_date": "2026-11-18"},
        {"alert_id": "A2", "publication_date": None},
    ])
    tags = register.summarize_alerts(pull)
    assert tags["pull_date"] == "2026-11-26"
    assert tags["alerts"] == "3"
    assert tags["unique_alert_ids"] == "2"
    assert tags["weekly_reports"] == "2"
    assert tags["first_alert_date"] == "2026-11-13"
    assert tags["last_alert_date"] == "2026-11-18"
    assert tags["licence"] == "CC0-1.0"
    assert all(isinstance(v, str) for v in tags.values())  # Azure ML tags must be strings


def test_summarize_listings_counts_products_and_languages(tmp_path):
    pull = tmp_path / "2026-11-27"
    pull.mkdir()
    write_jsonl(pull / "listings.jsonl", [
        {"item_id": "B1", "titles": {"en_CA": "Brogue"}},
        {"item_id": "B1", "titles": {"nl_NL": "Brogue voor dames"}},  # same product, other shop
        {"item_id": "B2", "titles": {"fr_FR": "Chaise", "en_GB": "Chair"}},
    ])
    tags = register.summarize_listings(pull)
    assert (tags["listings"], tags["products"]) == ("3", "2")
    assert (tags["titles_en"], tags["titles_nl"], tags["titles_fr"]) == ("2", "1", "1")
    assert tags["licence"] == "CC-BY-4.0"


def test_summarize_photos_needs_every_photo_on_disk(tmp_path):
    pull = tmp_path / "2026-11-27"
    (pull / "images" / "aa").mkdir(parents=True)
    (pull / "photo_subset.csv").write_text(
        "item_id,image_id,path\nB1,i1,aa/1.jpg\nB2,i1,aa/1.jpg\nB3,i2,aa/2.jpg\n")
    (pull / "images" / "aa" / "1.jpg").write_bytes(b"jpg")
    with pytest.raises(SystemExit):  # aa/2.jpg is not downloaded yet
        register.summarize_photos(pull)
    (pull / "images" / "aa" / "2.jpg").write_bytes(b"jpg")
    tags = register.summarize_photos(pull)
    assert (tags["products"], tags["image_files"]) == ("3", "2")


def test_files_to_upload_only_takes_the_matching_files(tmp_path):
    pull = tmp_path / "2026-11-27"
    for name in ["listings.jsonl", "photo_subset.csv", "raw/listings_0.json.gz", "images/aa/1.jpg"]:
        (pull / name).parent.mkdir(parents=True, exist_ok=True)
        (pull / name).write_text("x")
    listings = register.SOURCES["abo_listings"].patterns
    photos = register.SOURCES["abo_photos"].patterns
    names = lambda files: [f.relative_to(pull).as_posix() for f in files]  # noqa: E731
    assert names(register.files_to_upload(pull, listings)) == ["listings.jsonl"]
    assert names(register.files_to_upload(pull, photos)) == ["images/aa/1.jpg", "photo_subset.csv"]


def test_every_description_can_be_filled_from_its_tags():
    examples = {
        "safetygate": {"pull_date": "d", "alerts": "1", "weekly_reports": "1"},
        "abo_listings": {"pull_date": "d", "listings": "1", "products": "1"},
        "abo_photos": {"pull_date": "d", "products": "1", "image_files": "1"},
        "handwritten_test": {"pull_date": "d", "listings": "2", "languages": "fr,nl"},
    }
    for name, example in examples.items():  # public sources; officer_feedback is our own (#67)
        assert "CC" in register.SOURCES[name].about.format(**example)  # licence in the credit


def test_handwritten_snapshot_has_lf_files_and_a_content_hash(tmp_path):
    """#35: the git samples are copied into <date>-<hash>/ with LF endings; same text, same hash."""
    samples = tmp_path / "samples"
    samples.mkdir()
    nl = '{"listing_id": "HW-NL-01", "language": "nl", "alert_id": "SR/00001/26"}'
    fr = '{"listing_id": "HW-FR-01", "language": "fr", "alert_id": "SR/00002/26"}'
    (samples / "nl.jsonl").write_bytes((nl + "\r\n").encode())  # a Windows checkout
    (samples / "fr.jsonl").write_bytes((fr + "\n").encode())
    (samples / "README.md").write_text("readme", encoding="utf-8")
    (samples / "notes.txt").write_text("not copied", encoding="utf-8")

    pull = register.snapshot_samples(samples, tmp_path / "raw", "2026-12-10")
    assert pull.name.startswith("2026-12-10-") and len(pull.name) == len("2026-12-10-") + 8
    assert sorted(p.name for p in pull.iterdir()) == ["README.md", "fr.jsonl", "nl.jsonl"]
    assert b"\r" not in (pull / "nl.jsonl").read_bytes()

    tags = register.summarize_handwritten(pull)
    assert tags["listings"] == "2" and tags["alerts"] == "2" and tags["languages"] == "fr,nl"
    assert tags["listings_nl"] == "1" and tags["pull_date"] == pull.name
    again = register.snapshot_samples(samples, tmp_path / "raw2", "2026-12-11")
    assert register.summarize_handwritten(again)["content_sha"] == tags["content_sha"]


class Version:
    def __init__(self, version):
        self.version = version


def test_newest_version_is_the_highest_number():
    versions = [Version("2"), Version("10"), Version("draft"), Version("9")]
    assert register.newest(versions).version == "10"
    assert register.newest([]) is None


def test_a_weekly_pull_without_new_alerts_is_not_registered(tmp_path, monkeypatch, capsys):
    """#65: pull.json says 0 new alerts -> 'no new alerts', no Azure call at all."""
    pull = tmp_path / "safetygate" / "2026-12-11"
    (pull / "reports").mkdir(parents=True)
    write_jsonl(pull / "alerts.jsonl", [{"alert_id": "A1", "publication_date": "2026-12-04"}])
    (pull / "pull.json").write_text(json.dumps({"since": "2026-12-04", "new_alerts": 0}))
    assert register.summarize_alerts(pull)["new_alerts"] == "0"

    def no_azure():
        raise AssertionError("Azure must not be called")

    monkeypatch.setattr(register, "RAW_DIR", tmp_path)
    monkeypatch.setattr(register, "get_ml_client", no_azure)
    monkeypatch.setattr(sys, "argv", ["register.py", "safetygate"])
    register.main()
    assert "no new alerts" in capsys.readouterr().out


def test_feedback_tags_come_from_export_json(tmp_path):
    # #67: officer_feedback is registered from export_feedback.py's export.json; a pull with the
    # same last decision as the newest version is skipped (unchanged_tag).
    pull = tmp_path / "2026-12-08T1924"
    pull.mkdir()
    (pull / "export.json").write_text(json.dumps({
        "exported_at": "2026-12-08T19:24:41+00:00", "decisions": 6, "confirmed_match": 4,
        "not_a_match": 1, "needs_more_info": 1, "screenings": 6, "last_decision_id": 6,
        "bundle_versions": ["2", "4"]}), encoding="utf-8")
    tags = register.summarize_feedback(pull)
    assert tags["decisions"] == "6" and tags["bundle_versions"] == "2,4"
    assert tags["pull_date"] == "2026-12-08T1924"
    source = register.SOURCES["officer_feedback"]
    assert source.unchanged_tag == "last_decision_id" and source.datastore == "listings"
    assert "{decisions}" in source.about and source.about.format(**tags)
