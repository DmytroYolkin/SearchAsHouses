"""Unit tests for train_matcher: pair loader and batching (#21, no torch), MLflow (#22)."""

import json
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "azureml" / "components" / "train_matcher" / "src"))
import matcher_pairs as mp  # noqa: E402


def pair(alert_id, view, negative="Wooden garden bench"):
    return {"anchor": f"{alert_id} {view}", "positive": f"Alert text {alert_id}",
            "negative": negative, "alert_id": alert_id, "view": view,
            "negative_source": "similar"}


def write(folder, rows):
    (folder / "pairs.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_pair_loader_keeps_complete_triplets(tmp_path):
    broken = {**pair("A3", "title"), "negative": ""}  # an empty field: skipped
    write(tmp_path, [pair("A1", "title"), pair("A1", "description"), broken, pair("A2", "title")])
    pairs = mp.load_pairs(tmp_path)
    assert [p["alert_id"] for p in pairs] == ["A1", "A1", "A2"]
    assert set(pairs[0]) == {"anchor", "positive", "negative", "alert_id"}  # extra columns gone
    sample = mp.load_pairs(tmp_path, max_pairs=2, seed=1)
    assert len(sample) == 2 and sample == mp.load_pairs(tmp_path, max_pairs=2, seed=1)


def test_validation_split_keeps_all_views_of_an_alert_together():
    pairs = [pair(f"A{i}", view) for i in range(20) for view in ("title", "description")]
    train, val = mp.split_by_alert(pairs, share=0.2, seed=42)
    train_ids, val_ids = {p["alert_id"] for p in train}, {p["alert_id"] for p in val}
    assert len(val_ids) == 4 and not train_ids & val_ids
    assert len(train) + len(val) == len(pairs)


def test_batches_never_repeat_an_alert_or_a_text():
    # 10 alerts with 2 views each; every 5th pair shares the same negative text.
    pairs = [pair(f"A{i}", view, negative=f"Bench {i % 5}")
             for i in range(10) for view in ("title", "description")]
    batches = mp.batches_without_duplicates(pairs, size=8, seed=0)
    assert sorted(len(b) for b in batches)[-1] <= 8
    assert sorted(p["anchor"] for b in batches for p in b) == sorted(p["anchor"] for p in pairs)
    for batch in batches:
        alert_ids = [p["alert_id"] for p in batch]
        negatives = [p["negative"] for p in batch]
        assert len(set(alert_ids)) == len(alert_ids)  # no alert twice
        assert len(set(negatives)) == len(negatives)  # no negative text twice


def test_recall_at_k():
    ranked = [["A1", "A2"], ["A3", "A1"], ["A2", "A3"]]
    assert mp.recall_at_k(ranked, ["A1", "A1", "A1"], k=1) == 1 / 3
    assert mp.recall_at_k(ranked, ["A1", "A1", "A1"], k=2) == 2 / 3


def test_metrics_go_to_mlflow_without_empty_values():
    pytest.importorskip("sentence_transformers")  # needs torch: runs locally, skipped in CI
    import train_matcher as tm

    class FakeMlflow:
        def __init__(self):
            self.metrics = {}

        def log_metrics(self, values):
            self.metrics.update(values)

    fake = FakeMlflow()
    tm.log_results(fake, {"val_recall_at_10": 0.96, "train_pairs": 1900, "final_epoch_loss": None})
    assert fake.metrics == {"val_recall_at_10": 0.96, "train_pairs": 1900.0}


def test_no_mlflow_outside_azure_ml(monkeypatch):
    """#119: without MLFLOW_TRACKING_URI (a laptop run) nothing is logged, even with mlflow."""
    pytest.importorskip("sentence_transformers")
    import train_matcher as tm

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert tm.mlflow_or_none() is None
