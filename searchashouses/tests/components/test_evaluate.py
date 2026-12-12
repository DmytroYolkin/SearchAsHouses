"""Unit tests for the evaluate metrics and the deploy flag (#27): one test per metric."""

import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "azureml" / "components" / "evaluate" / "src"))
import metrics as m  # noqa: E402


def row(alert_id, group, *results):
    return {"alert_id": alert_id, "group": group, "results": list(results)}


# 4 positive listings (right alert found with score 0.9, 0.8, 0.6; one not found) + 4 normal ones.
ROWS = [
    row("A1", "en", ("A1", 0.9), ("A2", 0.5)),
    row("A2", "en", ("A9", 0.85), ("A2", 0.8)),  # right alert second
    row("A3", "nl", ("A3", 0.6), ("A1", 0.4)),
    row("A4", "nl", ("A7", 0.7), ("A8", 0.65)),  # right alert missing
    row(None, "listing", ("A5", 0.75)),
    row(None, "listing", ("A6", 0.55)),
    row(None, "listing", ("A1", 0.3)),
    row(None, "listing"),  # no candidates at all
]


def test_recall_at_k_overall_and_per_group():
    assert m.recall_at_k(ROWS) == 3 / 4
    assert m.recall_at_k(ROWS, k=1) == 2 / 4  # A2 is only second
    assert m.recall_by_group(ROWS) == {"en": 1.0, "nl": 0.5}  # normal listings have no group
    assert m.recall_at_k([r for r in ROWS if not r["alert_id"]]) is None


def test_verdict_threshold_is_the_highest_score_that_reaches_the_target():
    # Right-alert scores 0.9, 0.8, 0.6 of 4 matches. Target 50% -> 2 matches -> threshold 0.8.
    assert m.verdict_threshold(ROWS, target=0.5) == (0.8, 0.5)
    # Target 80% -> 4 matches needed, only 3 can be found -> lowest hit 0.6, catches 75%.
    assert m.verdict_threshold(ROWS, target=0.8) == (0.6, 0.75)
    assert m.verdict_threshold([r for r in ROWS if not r["alert_id"]]) == (None, 0.0)


def test_precision_at_the_threshold():
    # At 0.8 only the A1 row (top 0.9) and the A2 row (top 0.85) are flagged; both show their
    # right alert with a score >= 0.8 -> 2 of 2 correct.
    assert m.precision_at(ROWS, 0.8) == 1.0
    # At 0.6 flagged: A1, A2, A3 (right), A4 (wrong alerts), normal 0.75 -> 3 of 5 correct.
    assert m.precision_at(ROWS, 0.6) == 3 / 5
    assert m.precision_at(ROWS, 0.99) is None  # nothing flagged


def test_false_flags_per_1000_normal_listings():
    assert m.false_flags_per_1000(ROWS, 0.6) == 250.0  # 1 of 4 normal listings flagged
    assert m.false_flags_per_1000(ROWS, 0.5) == 500.0
    assert m.false_flags_per_1000(ROWS, 0.8) == 0.0


def test_language_gap_in_points():
    assert round(m.language_gap({"en": 0.91, "nl": 0.84, "fr": 0.86}), 6) == 7.0
    assert m.language_gap({"en": 0.9}) is None  # one language: no gap yet


def test_macro_f1_counts_every_label_equally():
    probs = [[0.9, 0.2], [0.8, 0.1], [0.1, 0.7], [0.2, 0.1]]
    targets = [[1, 0], [1, 0], [0, 1], [0, 1]]
    # Label 0 perfect (F1 1.0); label 1: 1 of 2 found, no false positive -> F1 2/3.
    assert round(m.macro_f1(probs, targets, [0.5, 0.5]), 6) == round((1 + 2 / 3) / 2, 6)


def test_bootstrap_gap_shows_a_clear_difference():
    a, b = [1.0] * 50, [0.0] * 50
    gap = m.bootstrap_gap(lambda idx: sum(a[i] for i in idx) / len(idx),
                          lambda idx: sum(b[i] for i in idx) / len(idx), n_rows=50, rounds=200)
    assert gap == {"low": 1.0, "median": 1.0, "high": 1.0}


def test_deploy_flag():
    candidate = {"recall_at_10": 0.85, "precision": 0.75}
    assert m.deploy_flag(candidate, None) is True  # no production bundle yet
    assert m.deploy_flag(candidate, {"recall_at_10": 0.80, "precision": 0.75}) is True
    assert m.deploy_flag(candidate, {"recall_at_10": 0.85, "precision": 0.70}) is False  # no gain
    assert m.deploy_flag(candidate, {"recall_at_10": 0.80, "precision": 0.80}) is False  # loses


def test_tune_thresholds_like_train_hazard():
    probs = [[0.35, 0.9]] * 5 + [[0.1, 0.8]] * 5
    targets = [[1, 1]] * 5 + [[0, 1]] * 5  # label 0 needs a low threshold; label 1 is always yes
    thresholds = m.tune_thresholds(probs, targets)
    assert 0.1 < thresholds[0] <= 0.35 and thresholds[1] == 0.5  # tie: nearest 0.5 wins
    assert m.tune_thresholds([[0.9]] * 4, [[1]] * 4) == [0.5]  # < 5 positives: default


def test_evaluate_rows_groups_and_retrieval_metrics():
    import evaluate as ev  # standard library at import time; models load only in main()

    pairs = [{"query": "q1", "alert_id": "A1", "label": 1, "view": "title"},
             {"query": "q2", "alert_id": "A2", "label": 1, "view": "title", "lang": "nl"},
             {"query": "n1", "alert_id": None, "label": 0, "view": "listing"}]
    results = [[("A1", 0.9)], [("A9", 0.7), ("A2", 0.6)], [("A5", 0.65)]]
    rows = ev.to_rows(pairs, results)
    assert [r["group"] for r in rows] == ["en-title", "nl-title", "listing"]
    report = ev.retrieval_metrics(rows, "matcher")
    assert report["matcher_recall_at_10"] == 1.0
    assert report["matcher_language_gap"] == 0.0  # en and nl both found
    assert report["matcher_verdict_threshold"] == 0.6  # 80% of 2 matches = both -> lowest hit
    assert report["matcher_false_flags_per_1000"] == 1000.0  # the normal listing (0.65) flagged
    assert ev.encode_labels(["Chemical", "Unknown risk"], ["Chemical", "Health risk / other"],
                            {"Chemical": "Chemical"}) == [1, 1]


def test_language_gap_uses_the_alerts_that_exist_in_every_language():
    """#37: only a share of the test alerts is translated; English has all of them."""
    import evaluate as ev

    pairs = [{"query": "e1", "alert_id": "A1", "label": 1, "view": "title"},
             {"query": "e2", "alert_id": "A2", "label": 1, "view": "title"},  # English only
             {"query": "n1", "alert_id": "A1", "label": 1, "view": "title", "lang": "nl"},
             {"query": "f1", "alert_id": "A1", "label": 1, "view": "title", "lang": "fr"}]
    results = [[("A1", 0.9)], [("A7", 0.9)], [("A1", 0.8)], [("A1", 0.7)]]
    report = ev.retrieval_metrics(ev.to_rows(pairs, results), "matcher")
    assert report["matcher_recall_at_10_lang_en"] == 0.5  # A2 is missed
    assert report["matcher_recall_at_10_lang_nl"] == 1.0
    assert report["matcher_language_gap"] == 0.0  # on A1 only: found in all three languages
    assert report["matcher_language_gap_alerts"] == 1


def test_flag_rate_per_group():
    """#72: share of each group's rows with a best score >= the threshold."""
    rates = m.flag_rate_by_group(ROWS, 0.7)
    assert rates == {"en": 1.0, "nl": 0.5, "listing": 0.25}


def test_country_metrics_group_small_countries_and_name_the_largest_gap():
    """#72: recall@10 and flag rate per origin country; < min_alerts test alerts -> other."""
    import evaluate as ev

    alerts = [{"alert_id": "C1", "country_of_origin": "People's Republic of China"},
              {"alert_id": "C2", "country_of_origin": "People's Republic of China"},
              {"alert_id": "G1", "country_of_origin": "Germany"},
              {"alert_id": "U1", "country_of_origin": None}]
    rows = [row("C1", "en-title", ("C1", 0.9)), row("C1", "nl-title", ("C1", 0.6)),
            row("C2", "en-title", ("C2", 0.8)),
            row("G1", "en-title", ("X1", 0.4)),  # missed, not flagged
            row("U1", "en-title", ("U1", 0.75)),
            row(None, "listing", ("C1", 0.95))]  # normal listings have no country
    out, table = ev.country_metrics(rows, alerts, 0.7, min_alerts=2)
    assert set(table) == {"People's Republic of China", "other", "unknown",
                          "largest_recall_at_10_gap", "largest_flag_rate_gap"}
    assert out["matcher_country_alerts_people_s_republic_of_china"] == 2
    assert out["matcher_country_recall_at_10_people_s_republic_of_china"] == 1.0
    assert out["matcher_country_flag_rate_people_s_republic_of_china"] == 2 / 3
    assert out["matcher_country_recall_at_10_other"] == 0.0  # Germany has only 1 alert
    assert out["matcher_country_flag_rate_unknown"] == 1.0
    assert out["matcher_country_recall_at_10_gap"] == 100.0
    assert table["largest_flag_rate_gap"] == {"low": "other", "high": "unknown", "points": 100.0}
    assert ev.country_slug("Türkiye") == "t_rkiye"


def test_deploy_flag_compares_with_production_on_the_same_rows():
    import evaluate as ev

    # Production matcher on the same test pairs: finds A1 and A3 but not A2 (#59).
    pairs = [{"query": "q1", "alert_id": "A1", "label": 1, "view": "title"},
             {"query": "q2", "alert_id": "A2", "label": 1, "view": "title"},
             {"query": "q3", "alert_id": "A3", "label": 1, "view": "title", "lang": "nl"},
             {"query": "n1", "alert_id": None, "label": 0, "view": "listing"}]
    production_rows = ev.to_rows(pairs, [[("A1", 0.9)], [("A7", 0.8)], [("A3", 0.7)],
                                         [("A5", 0.6)]])
    better = {"matcher_recall_at_10": 1.0, "matcher_precision": 1.0}
    out = ev.compare_with_production(better, production_rows)
    assert out["production_recall_at_10"] == 2 / 3 and out["deploy_flag"] == 1
    same = {"matcher_recall_at_10": 2 / 3, "matcher_precision": 1.0}
    assert ev.compare_with_production(same, production_rows)["deploy_flag"] == 0  # no gain
    assert ev.compare_with_production(same, None) == {"deploy_flag": 1}  # no production yet


def test_bundle_root_finds_the_nested_bundle(tmp_path):
    import evaluate as ev
    import pytest

    nested = tmp_path / "searchashouses-bundle" / "4" / "bundle"
    (nested / "matcher").mkdir(parents=True)
    (nested / "bundle.json").write_text("{}", encoding="utf-8")
    assert ev.bundle_root(tmp_path) == nested
    with pytest.raises(SystemExit):
        ev.bundle_root(nested / "matcher")


def test_feedback_metrics_from_officer_decisions():
    """#67: officer precision over judged possible matches; a confirmed no_match is missed."""
    import evaluate as ev

    decisions = [{"decision": "confirmed_match", "verdict": "possible_match"},
                 {"decision": "confirmed_match", "verdict": "possible_match"},
                 {"decision": "not_a_match", "verdict": "possible_match"},
                 {"decision": "needs_more_info", "verdict": "possible_match"},  # not judged
                 {"decision": "confirmed_match", "verdict": "no_match"}]  # missed by the model
    report = ev.feedback_metrics(decisions)
    assert report["feedback_decisions"] == 5 and report["feedback_confirmed"] == 3
    assert report["feedback_officer_precision"] == 2 / 3
    assert report["feedback_missed_matches"] == 1
    assert ev.feedback_metrics([])["feedback_officer_precision"] is None


def test_handwritten_listings_text_recall_and_verdict_share(tmp_path):
    """#35: gateway-like text, recall@1/@10 per language, BM25 recall and the verdict share."""
    import json

    import evaluate as ev

    rows = [{"listing_id": "HW-NL-01", "language": "nl", "brand": "VIGA", "title": "Rijgspel",
             "description": "Houten blokjes", "alert_id": "A"},
            {"listing_id": "HW-NL-02", "language": "nl", "brand": None, "title": "Knuffel",
             "description": "", "alert_id": "B"}]
    (tmp_path / "nl.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (tmp_path / "fr.jsonl").write_text(json.dumps(
        {"listing_id": "HW-FR-01", "language": "fr", "brand": "X", "title": "Hochet",
         "description": "Bois", "alert_id": "C"}), encoding="utf-8")
    listings = ev.handwritten_queries(tmp_path)
    assert [x["query"] for x in listings] == ["Hochet. X. Bois", "Rijgspel. VIGA. Houten blokjes",
                                              "Knuffel"]
    matcher = [[("C", 0.70)], [("A", 0.62), ("B", 0.40)], [("Z", 0.65), ("B", 0.50)]]
    bm25 = [[("C", 9.0)], [("Q", 5.0)], [("B", 3.0)]]
    report = ev.handwritten_metrics(listings, matcher, bm25, threshold=0.60)
    assert report["handwritten_listings"] == 3 and report["handwritten_recall_at_10"] == 1.0
    assert report["handwritten_recall_at_1"] == 2 / 3
    assert report["handwritten_recall_at_10_lang_fr"] == 1.0
    assert report["handwritten_bm25_recall_at_10"] == 2 / 3
    assert report["handwritten_flag_rate"] == 1.0  # every best alert reaches 0.60
    assert report["handwritten_caught_at_threshold"] == 2 / 3  # B only at 0.50



def test_hazard_metrics_on_alert_texts_and_listing_views(monkeypatch, tmp_path):
    """#199: the hazard model vs TF-IDF + LR on the alert texts and on their EN/NL/FR listing
    views. TF-IDF only learns English words; the fake multilingual model reads all three."""
    import evaluate as ev

    words = {"Choking": ("toy", "speelgoed", "jouet"), "Fire": ("charger", "lader", "chargeur")}
    labels = ["Choking", "Fire"]

    def fake_probs(hazard_dir, texts):
        probs = [[0.9 if any(w in t.lower() for w in words[label]) else 0.1 for label in labels]
                 for t in texts]
        return probs, {"labels": labels, "label_map": {x: x for x in labels},
                       "thresholds": dict.fromkeys(labels, 0.5)}

    monkeypatch.setattr(ev, "hazard_probs", fake_probs)
    documents = []
    for i in range(40):  # training alerts in English only
        label = labels[i % 2]
        text = f"small plastic toy number {i}" if label == "Choking" else f"usb charger {i}"
        documents.append({"alert_id": f"T{i}", "split": "train", "text": text,
                          "risk_types": [label]})
    documents += [{"alert_id": "A", "split": "test", "text": "wooden toy", "risk_types":
                   ["Choking"]},
                  {"alert_id": "B", "split": "test", "text": "phone charger", "risk_types":
                   ["Fire"]}]
    views = [{"query": "wooden toy", "alert_id": "A", "label": 1, "lang": "en"},
             {"query": "houten speelgoed", "alert_id": "A", "label": 1, "lang": "nl"},
             {"query": "phone charger", "alert_id": "B", "label": 1, "lang": "en"},
             {"query": "telefoon lader", "alert_id": "B", "label": 1, "lang": "nl"}]

    alone = ev.hazard_metrics(documents, tmp_path)
    report = ev.hazard_metrics(documents, tmp_path, views)
    assert "hazard_views_macro_f1" not in alone and alone["hazard_test_alerts"] == 2
    for key, value in alone.items():  # the alert-text numbers do not change with views
        assert report[key] == value
    assert report["hazard_views_count"] == 4 and report["hazard_views_nl_count"] == 2
    assert report["hazard_views_macro_f1"] == 1.0
    assert report["hazard_views_en_gap_points"] == 0.0  # TF-IDF reads English
    assert report["hazard_views_nl_gap_points"] > 0  # but not Dutch
    assert "hazard_views_fr_macro_f1" not in report  # no French views


def test_metrics_are_logged_in_chunks_and_a_failed_chunk_is_retried(monkeypatch):
    """#207: Azure ML answered one big log_batch with an Etag conflict. evaluate logs in
    chunks and tries a failed chunk again."""
    import evaluate as ev

    class FlakyMlflow:
        def __init__(self):
            self.calls, self.logged = [], {}

        def log_metrics(self, values):
            self.calls.append(len(values))
            if len(self.calls) == 2:  # the second request fails once
                raise RuntimeError("RESOURCE_ALREADY_EXISTS: Etag conflict")
            self.logged.update(values)

    monkeypatch.setattr(ev.time, "sleep", lambda seconds: None)
    fake = FlakyMlflow()
    metrics = {f"m{i}": float(i) for i in range(250)}
    ev.log_metrics_in_chunks(fake, metrics, chunk=100)
    assert fake.logged == metrics
    assert fake.calls == [100, 100, 100, 50]  # chunk 2 sent twice


def test_metrics_logging_gives_up_after_the_last_try(monkeypatch):
    import evaluate as ev

    class BrokenMlflow:
        def log_metrics(self, values):
            raise RuntimeError("down")

    monkeypatch.setattr(ev.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError):
        ev.log_metrics_in_chunks(BrokenMlflow(), {"a": 1.0}, tries=3)
