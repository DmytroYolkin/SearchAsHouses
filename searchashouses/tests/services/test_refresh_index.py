"""Tests for the weekly index refresh (#66): new alerts are added once, with the pipeline's text."""

import json
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "services" / "models"))
from models_service import refresh as rf  # noqa: E402
from models_service.bundle import Bundle  # noqa: E402
from models_service.main import create_app  # noqa: E402


def raw_alert(alert_id, product, brand, description, **extra):
    """An alert as ingest/safetygate.py writes it (raw, before validate_alerts)."""
    return {"alert_id": alert_id, "url": f"https://example.org/{alert_id}", "category": "Toys",
            "product": product, "brand": brand, "name": None, "model": "Unknown",
            "barcode": None, "danger": f"{product} is dangerous.", "description": description,
            "country_of_origin": "China", "publication_date": "2026-12-04",
            "risk_types": ["Choking"], **extra}


OLD = [raw_alert("SR/1/26", "Xylophone", "Melodia", "Wooden xylophone with metal strips."),
       raw_alert("SR/2/26", "Charger", "Volta", "USB charger that can overheat.",
                 risk_types=["Chemical"])]
NEW = [raw_alert("SR/3/26", "Doll", "Popi", "Soft doll, made in China, small buttons."),
       raw_alert("SR/4/26", "Ring", "Glim", "Adjustable ring with lead.",
                 risk_types=["chemical"])]


def tiny_encode(texts, dims=64):
    vectors = np.zeros((len(texts), dims), dtype="float32")
    for row, text in enumerate(texts):
        for word in text.lower().split():
            vectors[row, zlib.crc32(word.encode()) % dims] += 1
    return vectors


@pytest.fixture
def index_dir(tmp_path):
    """The index of a bundle that knows the two old alerts (as build_index saves it)."""
    texts, references = rf.new_alerts(OLD, set())
    vectors = tiny_encode(texts)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(tmp_path / "alerts.faiss"))
    (tmp_path / "alerts.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in references), encoding="utf-8")
    (tmp_path / "BUNDLE_VERSION.txt").write_text("5\n", encoding="utf-8")
    return tmp_path


def test_only_new_alerts_are_added_with_the_pipeline_text_and_details(index_dir):
    now = datetime(2026, 12, 11, 20, 5, tzinfo=timezone.utc)
    info = rf.refresh(index_dir, OLD + NEW, "safetygate/2026-12-11", tiny_encode, now)
    assert info["added"] == 2 and info["alerts"] == 4
    assert info["refreshed_at"] == "2026-12-11T20:05:00+00:00"
    assert info["source"] == "safetygate/2026-12-11"

    index = faiss.read_index(str(index_dir / "alerts.faiss"))
    references = [json.loads(line) for line in
                  (index_dir / "alerts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert index.ntotal == len(references) == 4
    doll = references[2]
    assert doll["alert_id"] == "SR/3/26" and doll["danger"] == "Doll is dangerous."
    assert doll["model"] is None  # cleaned like validate_alerts: "Unknown" -> None
    assert references[3]["risk_types"] == ["Chemical"]  # one spelling over the whole snapshot
    texts, _ = rf.new_alerts(OLD + NEW, {"SR/1/26", "SR/2/26"})
    assert [r["text"] for r in references[2:]] == texts  # the re-ranker reads this text (#70)
    assert references[2]["barcodes"] == []

    texts, _ = rf.new_alerts(NEW, set())
    assert "made in China" not in texts[0]  # origin removed like build_pairs
    vector = tiny_encode([texts[0]])
    faiss.normalize_L2(vector)
    _, rows = index.search(vector, 1)
    assert references[rows[0][0]]["alert_id"] == "SR/3/26"  # the new alert can be found


def test_a_second_run_adds_nothing(index_dir):
    rf.refresh(index_dir, OLD + NEW, "safetygate/2026-12-11", tiny_encode)
    info = rf.refresh(index_dir, OLD + NEW, "safetygate/2026-12-11", tiny_encode)
    assert info["added"] == 0 and info["alerts"] == 4
    assert not list(index_dir.glob("*.tmp"))


def test_the_index_of_another_bundle_is_not_touched(index_dir, tmp_path_factory):
    bundle = tmp_path_factory.mktemp("bundle")
    (bundle / "BUNDLE_VERSION.txt").write_text("4\n", encoding="utf-8")
    assert not rf.same_bundle(bundle, index_dir)
    (bundle / "BUNDLE_VERSION.txt").write_text("5\n", encoding="utf-8")
    assert rf.same_bundle(bundle, index_dir)


def test_the_newest_pull_folder_is_chosen():
    answer = """<?xml version="1.0" encoding="utf-8"?><EnumerationResults><Blobs>
      <BlobPrefix><Name>safetygate/2026-12-08/</Name></BlobPrefix>
      <BlobPrefix><Name>safetygate/2026-11-26/</Name></BlobPrefix>
    </Blobs></EnumerationResults>"""
    assert rf.pull_folders(answer)[-1] == "safetygate/2026-12-08/"
    url = rf.blob_url("https://acct.blob.core.windows.net/alerts", "?sv=x&sig=y",
                      restype="container", comp="list")
    assert url == "https://acct.blob.core.windows.net/alerts/?restype=container&comp=list&sv=x&sig=y"


def test_the_service_reloads_the_refreshed_index(index_dir):
    index = faiss.read_index(str(index_dir / "alerts.faiss"))
    references = [json.loads(line) for line in
                  (index_dir / "alerts.jsonl").read_text(encoding="utf-8").splitlines()]
    bundle = Bundle(encode=tiny_encode, hazard_probs=lambda texts: [[0.1] for _ in texts],
                    index=index, references=references, labels=["Choking"],
                    thresholds={"Choking": 0.5}, version="5", index_folder=index_dir)
    with TestClient(create_app(bundle)) as client:
        assert client.get("/model-info").json()["index"] == {
            "alerts": 2, "refreshed_at": None, "source": "bundle", "added": 0}
        rf.refresh(index_dir, OLD + NEW, "safetygate/2026-12-11", tiny_encode)
        assert client.post("/reload-index").json()["alerts"] == 4
        shown = client.get("/model-info").json()["index"]
        assert shown["alerts"] == 4 and shown["added"] == 2 and shown["refreshed_at"]
        found = client.post("/candidates", json={"text": "soft doll small buttons", "k": 1})
        assert found.json()["candidates"][0]["alert_id"] == "SR/3/26"
