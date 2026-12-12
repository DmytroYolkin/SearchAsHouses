"""Unit tests for hazard_rai (#73): the RAI tables and the binary wrapper (no torch needed)."""

import json
import pickle
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "azureml" / "components" / "train_hazard" / "src"))
import hazard_rai as hr  # noqa: E402

CONFIG = {"labels": ["Chemical", "Choking"], "max_length": 128,
          "thresholds": {"Chemical": 0.6, "Choking": 0.5}}


def model_files() -> dict:
    return {"hazard_config.json": json.dumps(CONFIG).encode("utf-8"), "head.pt": b"head",
            "encoder/config.json": b"{}"}


def fake_model(label: str = "Chemical") -> hr.HazardLabelModel:
    """Wrapper whose 'classifier' says P(label) = number of words / 10 and counts its calls."""
    model = hr.HazardLabelModel(model_files(), label)
    model.calls = []

    def scorer(texts):
        model.calls.append(list(texts))
        return [len(t.split()) / 10 for t in texts]

    model._scorer = scorer
    return model


def test_wrapper_scores_the_text_column_with_the_label_threshold():
    model = fake_model()
    assert model.threshold == 0.6 and model.classes_ == [0, 1]
    rows = [["one two three", "en", "title", "Toys", "other", 3, 1],  # FEATURES order
            ["a b c d e f g", "nl", "description", "Toys", "other", 7, 0]]
    probs = model.predict_proba(rows)
    assert probs.shape == (2, 2)
    assert probs[:, 1].tolist() == pytest.approx([0.3, 0.7])
    assert probs.sum(axis=1).tolist() == pytest.approx([1.0, 1.0])
    assert model.predict(rows).tolist() == [0, 1]  # 0.7 >= 0.6, 0.3 < 0.6
    assert model.calls == [["a b c d e f g", "one two three"]]  # second call came from the cache


def test_wrapper_reads_a_dataframe_and_pickles_without_the_loaded_model():
    pd = pytest.importorskip("pandas")
    model = fake_model()
    table = pd.DataFrame({"text": ["x y z w v u"], "language": ["fr"], "words": [6]})
    assert model.predict(table).tolist() == [1]
    copy = pickle.loads(pickle.dumps(model))
    assert copy._scorer is None and copy._cache == {}  # loaded again from the files on first use
    assert copy.files == model.files and copy.label == "Chemical"


def test_wrapper_refuses_an_unknown_label_and_a_wrong_folder(tmp_path):
    with pytest.raises(ValueError, match="not a label"):
        hr.HazardLabelModel(model_files(), "Fire")
    (tmp_path / "hazard_config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        hr.HazardLabelModel.from_folder(tmp_path)
    (tmp_path / "head.pt").write_bytes(b"head")
    (tmp_path / "metrics.json").write_text("{}", encoding="utf-8")
    (tmp_path / "encoder").mkdir()
    (tmp_path / "encoder" / "model.safetensors").write_bytes(b"weights")
    model = hr.HazardLabelModel.from_folder(tmp_path, "Choking")
    assert sorted(model.files) == ["encoder/model.safetensors", "hazard_config.json", "head.pt"]
    assert model.threshold == 0.5


def doc(alert_id, split, risks, category="Toys", country="People's Republic of China"):
    return {"alert_id": alert_id, "text": f"alert text {alert_id}", "split": split,
            "risk_types": risks, "category": category, "country_of_origin": country}


def test_rai_tables_rows_targets_and_cohorts():
    documents = [doc(f"T{i}", "train", ["Chemical"]) for i in range(50)]
    documents += [doc(f"U{i}", "train", ["Choking"]) for i in range(50)]
    documents += [doc("A", "test", ["Chemical", "Environment"]),
                  doc("B", "test", ["Choking"], category="Cosmetics", country=None),
                  doc("C", "test", ["Explosion"], category="Toys", country="Spain")]
    test_pairs = [
        {"query": "Lipstick red", "alert_id": "A", "label": 1, "view": "title", "lang": "en"},
        {"query": "Rode lippenstift", "alert_id": "A", "label": 1, "view": "title", "lang": "nl"},
        {"query": "Rattle", "alert_id": "B", "label": 1, "view": "description", "lang": "fr"},
        {"query": "Bang", "alert_id": "C", "label": 1, "view": "title", "lang": "en"},
        {"query": "Phone case", "alert_id": None, "label": 0, "view": "listing"},  # normal
    ]
    train, test = hr.rai_tables(documents, test_pairs, "Chemical", train_rows=10, min_alerts=2)
    assert len(train) == 10 and {r["view"] for r in train} == {"alert"}
    assert {r["language"] for r in train} == {"en"}
    assert [r["text"] for r in test] == ["Lipstick red", "Rode lippenstift", "Rattle", "Bang"]
    assert [r[hr.TARGET] for r in test] == [1, 1, 0, 0]
    assert [r["language"] for r in test] == ["en", "nl", "fr", "en"]
    # Toys has 2 test alerts (kept), Cosmetics 1 (-> Other); China 1 alert -> other, no country
    assert [r["category"] for r in test] == ["Toys", "Toys", "Other", "Toys"]
    assert [r["origin"] for r in test] == ["other", "other", "unknown", "other"]
    assert test[0]["words"] == 2
    assert all(list(r) == hr.FEATURES + [hr.TARGET] for r in train + test)
    with pytest.raises(ValueError, match="not a classifier label"):
        hr.rai_tables(documents, test_pairs, "Explosion")  # < 50 alerts: grouped into 'other'


def test_tables_are_written_as_mltable(tmp_path):
    hr.write_table([{"text": "a", hr.TARGET: 1}], tmp_path / "t")
    assert (tmp_path / "t" / "data.jsonl").read_text(encoding="utf-8") == \
        '{"text": "a", "target": 1}\n'
    assert "read_json_lines" in (tmp_path / "t" / "MLTable").read_text(encoding="utf-8")


def test_the_mlflow_pin_is_removed_from_the_model_dependencies(tmp_path):
    (tmp_path / "conda.yaml").write_text(
        "dependencies:\n- pip\n- pip:\n  - mlflow==3.18.0\n  - torch==2.15.0+cpu\n",
        encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("mlflow==3.18.0\ntransformers==5.24.1\n",
                                               encoding="utf-8")
    hr.drop_mlflow_pin(tmp_path)
    assert "mlflow" not in (tmp_path / "conda.yaml").read_text(encoding="utf-8")
    assert "torch==2.15.0+cpu" in (tmp_path / "conda.yaml").read_text(encoding="utf-8")
    assert (tmp_path / "requirements.txt").read_text(encoding="utf-8") == "transformers==5.24.1\n"


def test_a_model_class_from_main_is_refused(tmp_path):
    class HazardLabelModel(hr.HazardLabelModel):  # stands for the class of a script run as __main__
        pass

    with pytest.raises(TypeError, match="__main__"):
        hr.save_mlflow_model(HazardLabelModel(model_files(), "Chemical"), tmp_path / "m")


def test_binary_metrics_and_target_rules():
    m = hr.binary_metrics([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])  # tp 2, fn 1, fp 1, tn 1
    assert (m["rows"], m["positives"]) == (5, 3)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert hr.binary_metrics([0, 0], [0, 0])["precision"] == 0.0  # nothing predicted: 0, no crash
    assert hr.meets(0.7, ">=0.7") and not hr.meets(0.69, ">=0.7") and hr.meets(0.1, "<=0.1")
    with pytest.raises(ValueError):
        hr.meets(0.5, ">0.4")


def test_scorecard_targets_groups_fairness_and_cohorts():
    rows = ([{"language": "en", "view": "title", hr.TARGET: 1}] * 30
            + [{"language": "nl", "view": "title", hr.TARGET: 1}] * 30
            + [{"language": "fr", "view": "description", hr.TARGET: 1}] * 5  # too small for gaps
            + [{"language": "de", "view": "title", hr.TARGET: 0}] * 30)  # no positives
    y_pred = [1] * 30 + [1] * 15 + [0] * 15 + [0] * 5 + [0] * 30  # en 1.0, nl 0.5, fr/de 0.0
    config = {"model": "m", "summary": "s", "targets": {"recall": ">=0.6", "accuracy": ">=0.9"},
              "features": ["language", "view"],
              "fairness": {"metrics": ["recall"], "features": ["language"], "min_rows": 30,
                           "min_positives": 10},
              "cohorts": [["Dutch", "language", "nl"], ["Descriptions", "view", "description"]]}
    card = hr.scorecard(rows, y_pred, config)
    assert card["overall"]["recall"] == pytest.approx(45 / 65)
    met = [(t["metric"], t["met"]) for t in card["targets"]]
    assert met == [("recall", True), ("accuracy", False)]
    assert card["groups"]["language"]["fr"]["rows"] == 5
    # fr (5 rows) and de (no positives) are left out of the gaps
    assert card["fairness"] == [{"feature": "language", "metric": "recall", "best": "en",
                                 "worst": "nl", "difference": pytest.approx(0.5)}]
    assert card["cohorts"]["Dutch"]["recall"] == pytest.approx(0.5)
    assert card["cohorts"]["Descriptions"]["rows"] == 5
    page = hr.scorecard_markdown(card)
    assert "| recall | 0.692 | >=0.6 | yes |" in page and "| accuracy |" in page
    assert "| language | recall | en | nl | 0.500 |" in page
