"""Unit tests for train_hazard: labels and thresholds (#24, no torch) and MLflow names (#25)."""

import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "azureml" / "components" / "train_hazard" / "src"))
import hazard_labels as hl  # noqa: E402


def records(counts: dict) -> list[dict]:
    """counts {risk type: number of alerts} -> one single-label alert per count."""
    return [{"risk_types": [risk]} for risk, n in counts.items() for _ in range(n)]


def test_rare_risk_types_are_grouped_into_other():
    data = records({"Chemical": 60, "Choking": 50, "Explosion": 7, "Abrasion": 1})
    labels, mapping = hl.label_map(data, min_alerts=50)
    assert labels == ["Chemical", "Choking", hl.OTHER_LABEL]
    assert mapping["Explosion"] == mapping["Abrasion"] == hl.OTHER_LABEL
    assert mapping["Choking"] == "Choking"  # exactly min_alerts is enough


def test_risk_types_become_a_multi_label_target():
    labels, mapping = hl.label_map(records({"Chemical": 60, "Choking": 60, "Explosion": 1}))
    assert hl.encode(["Choking", "Chemical"], labels, mapping) == [1, 1, 0]
    assert hl.encode(["Explosion"], labels, mapping) == [0, 0, 1]
    assert hl.encode(["Never seen before"], labels, mapping) == [0, 0, 1]
    assert hl.encode([], labels, mapping) == [0, 0, 0]


def test_rare_labels_get_a_larger_class_weight():
    targets = [[1, 0]] * 50 + [[1, 1]] * 1 + [[0, 0]] * 49  # label 0: 51 of 100, label 1: 1
    common, rare = hl.pos_weights(targets)
    assert round(common, 2) == round((49 / 51) ** 0.5, 2)  # about 1: no extra weight
    assert rare == min(hl.MAX_POS_WEIGHT, 99**0.5)  # sqrt(99 negatives / 1 positive)
    assert hl.pos_weights([[1, 0]] * 2000)[1] == hl.MAX_POS_WEIGHT  # never positive: the cap


def test_threshold_is_chosen_for_the_best_f1():
    # Positives score 0.30-0.40, negatives 0.10-0.20: 0.5 misses them all, 0.25 is perfect.
    scores = [0.30, 0.32, 0.35, 0.38, 0.40, 0.10, 0.12, 0.15, 0.18, 0.20]
    truth = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    assert hl.f1(scores, truth, 0.5) == 0.0
    threshold = hl.best_threshold(scores, truth)
    assert hl.f1(scores, truth, threshold) == 1.0
    assert threshold == 0.30  # of the perfect thresholds (0.25 and 0.30), the one nearest 0.5


def test_too_few_positives_keep_the_default_threshold():
    scores = [0.3, 0.1, 0.1, 0.1]
    assert hl.best_threshold(scores, [1, 0, 0, 0]) == hl.DEFAULT_THRESHOLD


def test_thresholds_and_scores_per_label():
    labels = ["A", "B"]
    probs = [[0.9, 0.35]] * 5 + [[0.1, 0.05]] * 5
    targets = [[1, 1]] * 5 + [[0, 0]] * 5
    thresholds = hl.choose_thresholds(probs, targets)
    assert thresholds[0] == 0.5 and 0.05 < thresholds[1] <= 0.35  # B needs a lower threshold
    result = hl.scores(probs, targets, thresholds, labels)
    assert result == {"per_label_f1": {"A": 1.0, "B": 1.0}, "macro_f1": 1.0}
    assert hl.scores(probs, targets, [0.5, 0.5], labels)["macro_f1"] == 0.5  # B: F1 0 at 0.5


def test_validation_split_is_by_alert_and_repeatable():
    data = [{"alert_id": i} for i in range(100)]
    train, val = hl.split_validation(data, share=0.15, seed=42)
    assert len(val) == 15 and len(train) == 85
    assert not {r["alert_id"] for r in train} & {r["alert_id"] for r in val}
    assert hl.split_validation(data, share=0.15, seed=42) == (train, val)


def test_results_go_to_mlflow_with_safe_names():
    pytest.importorskip("torch")  # train_hazard.py needs torch: runs locally, skipped in CI
    import train_hazard as th

    class FakeMlflow:
        def __init__(self):
            self.metrics, self.files = {}, {}

        def log_metrics(self, values):
            self.metrics.update(values)

        def log_dict(self, data, name):
            self.files[name] = data

    fake = FakeMlflow()
    metrics = {"val_macro_f1": 0.7, "labels": 2,
               "val_per_label_f1": {"Chemical": 0.9, "Health risk / other": 0.5}}
    config = {"thresholds": {"Chemical": 0.3, "Health risk / other": 0.5}}
    th.log_results(fake, metrics, config)
    # val_macro_f1 is logged after every epoch (step = epoch, #71), not again at the end
    assert fake.metrics == {"labels": 2.0, "f1_chemical": 0.9,
                            "f1_health_risk_other": 0.5, "threshold_chemical": 0.3,
                            "threshold_health_risk_other": 0.5}
    assert fake.files == {"hazard_config.json": config}


def test_no_mlflow_outside_azure_ml(monkeypatch):
    """#119: without MLFLOW_TRACKING_URI (a laptop run) nothing is logged, even with mlflow."""
    pytest.importorskip("torch")
    import train_hazard as th

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert th.mlflow_or_none() is None


def test_pipeline_sweeps_train_hazard_within_the_quota():
    """#71: the hazard step is a sweep over train_hazard's own inputs, ranked on the metric that
    train_hazard logs per epoch, one trial at a time (one D4s_v3 node in the quota)."""
    import yaml

    project = Path(__file__).resolve().parents[2]
    pipeline = yaml.safe_load((project / "azureml" / "pipelines" / "train_pipeline.yml")
                              .read_text(encoding="utf-8"))
    component = yaml.safe_load((project / "azureml" / "components" / "train_hazard" /
                                "component.yml").read_text(encoding="utf-8"))
    source = (project / "azureml" / "components" / "train_hazard" / "src" /
              "train_hazard.py").read_text(encoding="utf-8")
    sweep = pipeline["jobs"]["hazard"]
    assert sweep["type"] == "sweep"
    assert sweep["trial"] == "../components/train_hazard/component.yml"
    assert set(sweep["search_space"]) <= set(component["inputs"])
    assert sweep["limits"]["max_concurrent_trials"] == 1
    assert sweep["limits"]["max_total_trials"] <= 8
    # #209: ranked on the listing views of the validation alerts, logged per epoch
    assert sweep["objective"] == {"goal": "maximize", "primary_metric": "val_views_macro_f1"}
    assert 'log_metric("val_views_macro_f1"' in source  # early termination needs it per epoch
    assert sweep["inputs"]["pairs"] == "${{parent.jobs.pairs.outputs.train}}"
    assert component["inputs"]["pairs"]["optional"] is True
    for step in ("evaluate", "register"):  # the best trial's model goes on
        assert pipeline["jobs"][step]["inputs"]["hazard"] == "${{parent.jobs.hazard.outputs.model}}"


def test_sweep_sampling_algorithm_is_sent_as_a_plain_name():
    """#205: in a pipeline the sweep node's sampling algorithm must reach Azure ML as a plain
    name ("random"); the dict form with a seed was refused ("Algorithm  is not supported")."""
    pytest.importorskip("azure.ai.ml")
    from azure.ai.ml import load_job

    pipeline = load_job(PROJECT / "azureml" / "pipelines" / "train_pipeline.yml")
    rest = pipeline.jobs["hazard"]._to_rest_object()
    assert rest["sampling_algorithm"] in ("random", "grid", "bayesian")


def test_validation_views_are_listing_texts_of_validation_alerts_only():
    """#209: the sweep's metric uses the build_pairs anchors of the validation alerts."""
    pairs = [{"anchor": "Lego set 123", "alert_id": "V1", "lang": "en", "view": "title"},
             {"anchor": "Lego set 123", "alert_id": "V1", "lang": "en", "view": "title"},
             {"anchor": "Bouwset van Lego", "alert_id": "V1", "lang": "nl", "view": "title"},
             {"anchor": "Phone charger", "alert_id": "T1", "lang": "en", "view": "title"},
             {"anchor": "", "alert_id": "V2", "lang": "en", "view": "description"}]
    views = hl.validation_views(pairs, {"V1", "V2"})
    assert [(v["text"], v["lang"]) for v in views] == [("Lego set 123", "en"),
                                                        ("Bouwset van Lego", "nl")]
    many = [{"anchor": f"text {i}", "alert_id": "V1"} for i in range(50)]
    sample = hl.validation_views(many, {"V1"}, limit=10, seed=1)
    assert len(sample) == 10 and sample == hl.validation_views(many, {"V1"}, limit=10, seed=1)
