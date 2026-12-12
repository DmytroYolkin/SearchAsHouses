"""Unit tests for register_bundle (#29): the tag builder and the bundle folder (no Azure)."""

import json
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "azureml" / "components" / "register_bundle" / "src"))
import register_bundle as rb  # noqa: E402

DEPLOY = {"deploy": True, "verdict_threshold": 0.6127604}
METRICS = {"matcher_recall_at_10": 0.9058, "matcher_precision": 0.878,
           "matcher_false_flags_per_1000": 3.5, "hazard_macro_f1": 0.5526,
           "tfidf_macro_f1": 0.5095, "bm25_recall_at_10": 0.9366}


def test_tag_builder_returns_every_needed_tag():
    tags = rb.build_tags({"safetygate_alerts": "1", "abo_listings": "1"}, "06e3e6b", DEPLOY,
                         METRICS)
    assert tags["safetygate_alerts_version"] == "1" and tags["abo_listings_version"] == "1"
    assert tags["git_commit"] == "06e3e6b"
    assert tags["deploy_flag"] == "true"
    assert tags["verdict_threshold"] == "0.6128"  # the gateway reads it
    assert tags["matcher_recall_at_10"] == "0.9058" and tags["hazard_macro_f1"] == "0.5526"
    assert "bm25_recall_at_10" not in tags  # only the headline metrics
    assert all(isinstance(value, str) for value in tags.values())  # Azure ML tags are text


def test_tag_builder_refuses_missing_traceability():
    with pytest.raises(ValueError):
        rb.build_tags({"safetygate_alerts": "1"}, "not-a-commit", DEPLOY, METRICS)
    with pytest.raises(ValueError):
        rb.build_tags({"safetygate_alerts": ""}, "06e3e6b", DEPLOY, METRICS)
    no_deploy = rb.build_tags({"safetygate_alerts": "2"}, "a" * 40,
                              {"deploy": False, "verdict_threshold": 0.7}, {})
    assert no_deploy["deploy_flag"] == "false" and no_deploy["verdict_threshold"] == "0.7000"


def test_assemble_puts_all_parts_in_one_folder(tmp_path):
    parts = {}
    for name in rb.PARTS:
        parts[name] = tmp_path / "in" / name
        parts[name].mkdir(parents=True)
        (parts[name] / f"{name}.bin").write_text(name)
    report = tmp_path / "report"
    report.mkdir()
    (report / "metrics.json").write_text(json.dumps(METRICS))
    (report / "deploy.json").write_text(json.dumps(DEPLOY))
    tags = {"git_commit": "06e3e6b"}
    folder = rb.assemble(parts, report, tmp_path / "bundle", tags)
    assert sorted(p.name for p in folder.iterdir()) == [
        "bundle.json", "deploy.json", "hazard", "index", "matcher", "metrics.json"]
    assert (folder / "index" / "index.bin").read_text() == "index"
    manifest = json.loads((folder / "bundle.json").read_text())
    assert manifest == {"model_name": "searchashouses-bundle", "parts": ["matcher", "index",
                                                                         "hazard"], "tags": tags}


def test_the_reranker_is_an_optional_part_of_the_bundle(tmp_path):
    """#70: train_reranker's output goes to reranker/ and bundle.json lists it."""
    parts = {}
    for name in (*rb.PARTS, "reranker"):
        parts[name] = tmp_path / "in" / name
        parts[name].mkdir(parents=True)
        (parts[name] / f"{name}.bin").write_text(name)
    (parts["reranker"] / "metrics.json").write_text(json.dumps(
        {"test_reranker_recall_at_1": 0.8714, "test_reranker_recall_at_10": 0.912,
         "test_matcher_recall_at_1": 0.789}))
    report = tmp_path / "report"
    report.mkdir()
    (report / "metrics.json").write_text(json.dumps(METRICS))
    (report / "deploy.json").write_text(json.dumps(DEPLOY))

    tags = {"git_commit": "06e3e6b", **rb.reranker_tags(parts["reranker"])}
    assert tags["reranker"] == "true" and tags["reranker_recall_at_1"] == "0.8714"
    assert tags["reranker_recall_at_10"] == "0.9120"
    folder = rb.assemble(parts, report, tmp_path / "with", tags)
    assert (folder / "reranker" / "reranker.bin").read_text() == "reranker"
    manifest = json.loads((folder / "bundle.json").read_text())
    assert manifest["parts"] == ["matcher", "index", "hazard", "reranker"]

    without = rb.assemble({**parts, "reranker": None}, report, tmp_path / "without", {})
    assert not (without / "reranker").exists() and rb.reranker_tags(None) == {}
    assert json.loads((without / "bundle.json").read_text())["parts"] == list(rb.PARTS)
