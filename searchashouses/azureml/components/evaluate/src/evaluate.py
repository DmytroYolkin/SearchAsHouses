"""evaluate (#28): scores the trained models and the baselines on the test split.

Matching (the test pairs of build_pairs: alert views + normal ABO listings):
    matcher + FAISS index, BM25 and barcode/brand match -> recall@10 (overall, per group and per
    language), verdict threshold, precision, false flags per 1,000, language gap (on the alerts
    that have queries in every language, #37). For the matcher also recall@10 and flag rate per
    origin country of the alert (#72, fairness check; table in country.json).
Risk types (the test alerts of the documents): hazard classifier vs TF-IDF + LR -> macro-F1,
    the gap and its bootstrap 95% interval, on the English alert texts and (#199) on the
    EN/NL/FR listing views of the same alerts (the build_pairs test queries with a right alert:
    what /screen classifies; the target since #113), overall and per language.
Hand-written listings (#35, optional input): matcher and BM25 recall@10 (overall and per
    language) on the BelBazaar-style test listings of data/samples/handwritten, and the share
    that the verdict threshold flags. Not used for the deploy flag.
Deploy flag (#59): true without a production bundle. Otherwise the production matcher is scored
    on the same test queries and alerts, and the flag is true only with a higher matcher recall@10
    and no lower precision (metrics.deploy_flag).

Outputs (report folder): metrics.json (everything), deploy.json (flag, verdict threshold) and
country.json (#72).
Inside Azure ML every number also goes to MLflow.
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import baselines as bl
import metrics as m

VAL_SHARE, SEED = 0.15, 42  # the same validation rule as train_hazard, for the TF-IDF thresholds
MIN_COUNTRY_ALERTS = 10  # origin countries with fewer test alerts are grouped as "other" (#72)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def to_rows(test_pairs: list[dict], results: list[list[tuple]]) -> list[dict]:
    """Scored rows for metrics.py: group = <language>-<view> for matches, 'listing' otherwise."""
    rows = []
    for pair, found in zip(test_pairs, results):
        lang = pair.get("lang", "en")
        rows.append({"alert_id": pair["alert_id"] if pair["label"] else None, "lang": lang,
                     "group": f"{lang}-{pair['view']}" if pair["label"] else "listing",
                     "results": found})
    return rows


def retrieval_metrics(rows: list[dict], prefix: str) -> dict:
    """All matching metrics of one method, as flat MLflow-ready names."""
    out = {f"{prefix}_recall_at_10": m.recall_at_k(rows)}
    for group, value in m.recall_by_group(rows).items():
        out[f"{prefix}_recall_at_10_{group}"] = value
    matches = [{**r, "group": r["lang"]} for r in rows if r["alert_id"]]
    by_language = m.recall_by_group(matches)
    for lang, value in by_language.items():
        out[f"{prefix}_recall_at_10_lang_{lang}"] = value
    # The gap compares the same alerts: only those with queries in every language (#37: only a
    # share of the test alerts is translated). If there are none, all matches are used.
    languages_of = {}
    for r in matches:
        languages_of.setdefault(r["alert_id"], set()).add(r["lang"])
    common = {a for a, langs in languages_of.items() if langs == set(by_language)}
    same_alerts = [r for r in matches if r["alert_id"] in common] or matches
    out[f"{prefix}_language_gap"] = m.language_gap(m.recall_by_group(same_alerts))
    out[f"{prefix}_language_gap_alerts"] = len(common)
    threshold, caught = m.verdict_threshold(rows)
    out[f"{prefix}_verdict_threshold"] = threshold
    out[f"{prefix}_caught_at_threshold"] = caught
    if threshold is not None:
        out[f"{prefix}_precision"] = m.precision_at(rows, threshold)
        out[f"{prefix}_false_flags_per_1000"] = m.false_flags_per_1000(rows, threshold)
    return out


def country_slug(name: str) -> str:
    """Metric name part for MLflow: "People's Republic of China" -> people_s_republic_of_china."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def country_metrics(rows: list[dict], alerts: list[dict], threshold, prefix: str = "matcher",
                    min_alerts: int = MIN_COUNTRY_ALERTS) -> tuple[dict, dict]:
    """recall@10 and flag rate per origin country of the right alert (#72).

    Only the match rows count (normal listings have no origin country). A country keeps its
    name when it has at least `min_alerts` test alerts; smaller ones become "other", alerts
    without a country "unknown". Flag rate = share of the country's queries flagged at the
    verdict threshold. Returns the flat MLflow metrics and a table for country.json.
    """
    origin = {a["alert_id"]: (a.get("country_of_origin") or "").strip() for a in alerts}
    matches = [r for r in rows if r["alert_id"]]
    alerts_of = {}
    for r in matches:
        alerts_of.setdefault(origin.get(r["alert_id"]) or "unknown", set()).add(r["alert_id"])

    def group(row):
        country = origin.get(row["alert_id"]) or "unknown"
        return country if country == "unknown" or len(alerts_of[country]) >= min_alerts \
            else "other"

    grouped = [{**r, "group": group(r)} for r in matches]
    recall = m.recall_by_group(grouped)
    flags = m.flag_rate_by_group(grouped, threshold) if threshold is not None else {}
    countries = {g: {"alerts": len({r["alert_id"] for r in grouped if r["group"] == g}),
                     "queries": sum(1 for r in grouped if r["group"] == g),
                     "recall_at_10": recall[g], "flag_rate": flags.get(g)} for g in recall}
    countries = dict(sorted(countries.items(), key=lambda item: -item[1]["alerts"]))  # big first
    out, table = {}, dict(countries)
    for g, row in countries.items():
        slug = country_slug(g)
        out[f"{prefix}_country_alerts_{slug}"] = row["alerts"]
        out[f"{prefix}_country_recall_at_10_{slug}"] = row["recall_at_10"]
        if row["flag_rate"] is not None:
            out[f"{prefix}_country_flag_rate_{slug}"] = row["flag_rate"]
    for metric in ("recall_at_10", "flag_rate"):
        values = {g: row[metric] for g, row in countries.items() if row[metric] is not None}
        if len(values) >= 2:
            low, high = min(values, key=values.get), max(values, key=values.get)
            out[f"{prefix}_country_{metric}_gap"] = 100 * (values[high] - values[low])
            table[f"largest_{metric}_gap"] = {"low": low, "high": high,
                                               "points": 100 * (values[high] - values[low])}
    return out, table


def encode_labels(risk_types: list[str], labels: list[str], label_map: dict) -> list[int]:
    """0/1 per label with the hazard model's own map (unknown risk types -> the 'other' label)."""
    other = next((label for label in labels if "other" in label.lower()), None)
    wanted = {label_map.get(risk, other) for risk in risk_types}
    return [1 if label in wanted else 0 for label in labels]


def matcher_results(matcher_dir: Path, index_dir: Path, queries: list[str], k: int = 10):
    """Top k (alert_id, cosine) per query from the matcher and the FAISS index."""
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(matcher_dir), device="cpu")
    index = faiss.read_index(str(index_dir / "alerts.faiss"))
    references = read_jsonl(index_dir / "alerts.jsonl")
    vectors = np.asarray(model.encode(queries, batch_size=64, normalize_embeddings=True),
                         dtype="float32")
    scores, rows = index.search(vectors, k)
    return [[(references[r]["alert_id"], float(s)) for r, s in zip(row, score) if r >= 0]
            for row, score in zip(rows, scores)]


def handwritten_queries(folder: Path) -> list[dict]:
    """The hand-written listings (#34, #35) with the text the gateway sends to the matcher.

    gateway: title. brand. description, origin phrases removed; the listings hold none
    (checked by tests/ingest/test_handwritten.py), so the plain join is the same text.
    """
    listings = []
    for path in sorted(folder.rglob("*.jsonl")):
        for row in read_jsonl(path):
            parts = (row["title"], row.get("brand") or "", row.get("description") or "")
            listings.append({"query": ". ".join(p for p in parts if p),
                             "alert_id": row["alert_id"], "lang": row["language"]})
    return listings


def handwritten_metrics(listings: list[dict], matcher: list[list[tuple]],
                        bm25: list[list[tuple]], threshold: float | None) -> dict:
    """recall@1/@10 (+ per language) of the matcher, BM25 recall@10, and the verdict share.

    flag_rate: share of the listings whose best alert reaches the verdict threshold
    (possible_match); caught_at_threshold: share whose right alert is in the top 10 with a
    score at or above the threshold.
    """
    rows = [{"alert_id": x["alert_id"], "group": x["lang"], "results": found}
            for x, found in zip(listings, matcher)]
    out = {"handwritten_listings": len(rows),
           "handwritten_recall_at_10": m.recall_at_k(rows),
           "handwritten_recall_at_1": m.recall_at_k(rows, k=1),
           "handwritten_bm25_recall_at_10": m.recall_at_k(
               [{**r, "results": found} for r, found in zip(rows, bm25)])}
    for lang, value in m.recall_by_group(rows).items():
        out[f"handwritten_recall_at_10_lang_{lang}"] = value
    if threshold is not None and rows:
        out["handwritten_flag_rate"] = sum(m.is_flagged(r, threshold) for r in rows) / len(rows)
        caught = [m.right_score(r) for r in rows]
        out["handwritten_caught_at_threshold"] = sum(
            s is not None and s >= threshold for s in caught) / len(rows)
    return out


def bundle_root(folder: Path) -> Path:
    """The folder of a registered bundle that holds bundle.json (a mount may nest it)."""
    manifests = list(folder.rglob("bundle.json"))
    if len(manifests) != 1:
        raise SystemExit(f"production: expected one bundle.json, found {len(manifests)}")
    return manifests[0].parent


def production_results(matcher_dir: Path, documents: list[dict], queries: list[str],
                       k: int = 10):
    """Top k (alert_id, cosine) per query for the production matcher (#59).

    The production bundle's own index is not used: it may hold another set of alerts (an older
    data version). The production matcher encodes this run's alert texts into an exact index
    instead, so both matchers search the same alerts with the same queries: only the model differs.
    """
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(matcher_dir), device="cpu")

    def encode(texts):
        return np.asarray(model.encode(texts, batch_size=64, normalize_embeddings=True),
                          dtype="float32")

    vectors = encode([d["text"] for d in documents])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    scores, rows = index.search(encode(queries), k)
    return [[(documents[r]["alert_id"], float(s)) for r, s in zip(row, score) if r >= 0]
            for row, score in zip(rows, scores)]


def compare_with_production(report: dict, production_rows: list[dict] | None) -> dict:
    """Deploy flag (#59): the new matcher against the production matcher on the same test rows.

    No production bundle -> flag 1. Otherwise the production matcher gets the same metrics
    (its own verdict threshold) and the flag needs a higher recall@10 and no lower precision.
    Returns the production_* headline metrics and deploy_flag (0/1).
    """
    candidate = {"recall_at_10": report["matcher_recall_at_10"],
                 "precision": report.get("matcher_precision")}
    if production_rows is None:
        return {"deploy_flag": int(m.deploy_flag(candidate, None))}
    scored = retrieval_metrics(production_rows, "production")
    out = {key: scored.get(key) for key in (
        "production_recall_at_10", "production_precision", "production_false_flags_per_1000",
        "production_verdict_threshold")}
    previous = {"recall_at_10": out["production_recall_at_10"],
                "precision": out["production_precision"]}
    out["deploy_flag"] = int(m.deploy_flag(candidate, previous))
    return out


def hazard_probs(hazard_dir: Path, texts: list[str]) -> tuple[list, dict]:
    """Probabilities of the hazard classifier (encoder + mean pooling + linear head + sigmoid)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    config = json.loads((hazard_dir / "hazard_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(hazard_dir / "encoder"))
    encoder = AutoModel.from_pretrained(str(hazard_dir / "encoder")).eval()
    head = torch.nn.Linear(encoder.config.hidden_size, len(config["labels"]))
    head.load_state_dict(torch.load(hazard_dir / "head.pt"))
    probs = []
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            enc = tokenizer(texts[start:start + 64], padding=True, truncation=True,
                            max_length=config["max_length"], return_tensors="pt")
            tokens = encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            probs += torch.sigmoid(head(pooled)).tolist()
    return probs, config


def grouped_gap(model, base, targets, groups: list[list[int]], prefix: str) -> dict:
    """macro-F1 of the hazard model and TF-IDF + LR on rows grouped by alert, the gap in points
    and its bootstrap 95% interval. A round resamples whole alerts, so all views of an alert
    stay together. model / base = (probabilities per row, thresholds per label)."""
    def scorer(probs, thresholds):
        def score(picked):
            rows = [r for g in picked for r in groups[g]]
            return m.macro_f1([probs[r] for r in rows], [targets[r] for r in rows], thresholds)
        return score

    model_f1, base_f1 = scorer(*model), scorer(*base)
    everything = list(range(len(groups)))
    gap = m.bootstrap_gap(model_f1, base_f1, len(groups))
    return {f"hazard_{prefix}macro_f1": model_f1(everything),
            f"tfidf_{prefix}macro_f1": base_f1(everything),
            f"hazard_{prefix}gap_points": 100 * (model_f1(everything) - base_f1(everything)),
            f"hazard_{prefix}gap_low_points": 100 * gap["low"],
            f"hazard_{prefix}gap_high_points": 100 * gap["high"]}


def hazard_metrics(documents: list[dict], hazard_dir: Path,
                   test_pairs: list[dict] | None = None) -> dict:
    """Hazard classifier vs TF-IDF + LR (macro-F1, gap, bootstrap interval) on the test alerts'
    English texts and, with test_pairs, on their EN/NL/FR listing views (#199)."""
    train = [d for d in documents if d["split"] == "train"]
    test = [d for d in documents if d["split"] == "test"]
    by_id = {d["alert_id"]: d for d in test}
    views = [p for p in test_pairs or [] if p.get("alert_id") in by_id]
    texts = [d["text"] for d in test] + [p["query"] for p in views]
    model_probs, config = hazard_probs(hazard_dir, texts)
    labels, label_map = config["labels"], config["label_map"]
    y_test = [encode_labels(d["risk_types"], labels, label_map) for d in test]

    # TF-IDF + LR gets the same treatment as the hazard model: thresholds from a random 15%.
    shuffled = list(train)
    random.Random(SEED).shuffle(shuffled)
    n_val = round(len(shuffled) * VAL_SHARE)
    fit, val = shuffled[n_val:], shuffled[:n_val]
    y_fit = [encode_labels(d["risk_types"], labels, label_map) for d in fit]
    y_val = [encode_labels(d["risk_types"], labels, label_map) for d in val]
    both = bl.tfidf_lr([d["text"] for d in fit], y_fit, [d["text"] for d in val] + texts)
    base_val, base_rest = both[:len(val)], both[len(val):]
    base_thresholds = m.tune_thresholds(base_val, y_val)
    model_thresholds = [config["thresholds"][label] for label in labels]

    n = len(test)
    report = grouped_gap((model_probs[:n], model_thresholds), (base_rest[:n], base_thresholds),
                         y_test, [[i] for i in range(n)], "")
    report["hazard_test_alerts"] = n
    if not views:
        return report
    y_views = [encode_labels(by_id[p["alert_id"]]["risk_types"], labels, label_map)
               for p in views]
    model_views = (model_probs[n:], model_thresholds)
    base_views = (base_rest[n:], base_thresholds)
    for lang in (None, "en", "nl", "fr"):
        groups = {}
        for i, p in enumerate(views):
            if lang in (None, p.get("lang")):
                groups.setdefault(p["alert_id"], []).append(i)
        if not groups:
            continue
        prefix = "views_" if lang is None else f"views_{lang}_"
        report.update(grouped_gap(model_views, base_views, y_views, list(groups.values()),
                                  prefix))
        report[f"hazard_{prefix}count"] = sum(len(g) for g in groups.values())
    return report


def log_metrics_in_chunks(mlflow, metrics: dict, chunk: int = 100, tries: int = 3,
                          wait: float = 10.0) -> None:
    """Log the metrics to MLflow in requests of `chunk` metrics; a failed request is tried
    again after `wait` seconds (`tries` times in all). One request with every metric was
    answered by Azure ML with 'Etag conflict' and failed the step (#207)."""
    items = list(metrics.items())
    for start in range(0, len(items), chunk):
        part = dict(items[start:start + chunk])
        for attempt in range(1, tries + 1):
            try:
                mlflow.log_metrics(part)
                break
            except Exception as error:  # MLflow's RestException and network errors
                if attempt == tries:
                    raise
                print(f"log_metrics failed ({str(error)[:120]}); try {attempt + 1} of {tries}")
                time.sleep(wait)


def feedback_metrics(decisions: list[dict]) -> dict:
    """Officer decisions (#67) on screenings of the deployed bundles: the results in practice.

    The export has no listing text, so the decisions cannot be test queries for the new matcher;
    they show how the bundles in production did. officer_precision = confirmed / (confirmed +
    not a match) over possible matches; missed = a match the officer confirmed on a no_match.
    """
    judged = [d for d in decisions
              if d["verdict"] == "possible_match" and d["decision"] != "needs_more_info"]
    confirmed = sum(d["decision"] == "confirmed_match" for d in judged)
    return {"feedback_decisions": len(decisions),
            "feedback_confirmed": sum(d["decision"] == "confirmed_match" for d in decisions),
            "feedback_not_a_match": sum(d["decision"] == "not_a_match" for d in decisions),
            "feedback_needs_more_info": sum(d["decision"] == "needs_more_info" for d in decisions),
            "feedback_officer_precision": confirmed / len(judged) if judged else None,
            "feedback_missed_matches": sum(d["decision"] == "confirmed_match"
                                           and d["verdict"] == "no_match" for d in decisions)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matcher", required=True, help="train_matcher model folder")
    parser.add_argument("--index", required=True, help="build_index output folder")
    parser.add_argument("--hazard", required=True, help="train_hazard model folder")
    parser.add_argument("--test", required=True, help="build_pairs test folder (pairs.jsonl)")
    parser.add_argument("--documents", required=True, help="build_pairs documents folder")
    parser.add_argument("--alerts", required=True, help="validate_alerts output (alerts.jsonl)")
    parser.add_argument("--production", default=None, help="production bundle folder (#59)")
    parser.add_argument("--feedback", default=None, help="officer_feedback folder (#67)")
    parser.add_argument("--handwritten", default=None, help="handwritten_test folder (#35)")
    parser.add_argument("--report", required=True, help="output folder")
    args = parser.parse_args()

    test_pairs = read_jsonl(Path(args.test) / "pairs.jsonl")
    documents = read_jsonl(Path(args.documents) / "alerts.jsonl")
    alerts = read_jsonl(Path(args.alerts) / "alerts.jsonl")
    queries = [p["query"] for p in test_pairs]

    report = {}
    matcher = to_rows(test_pairs, matcher_results(Path(args.matcher), Path(args.index), queries))
    report.update(retrieval_metrics(matcher, "matcher"))
    by_country, country_table = country_metrics(matcher, alerts,
                                                report["matcher_verdict_threshold"])
    report.update(by_country)
    report.update(retrieval_metrics(to_rows(test_pairs, bl.bm25_rank(queries, documents)), "bm25"))
    codes = [[(a, 1.0) for a in found] for found in bl.code_match(queries, alerts)]
    report.update(retrieval_metrics(to_rows(test_pairs, codes), "code"))
    positives = [p for p in test_pairs if p.get("label") == 1]  # views of test alerts
    report.update(hazard_metrics(documents, Path(args.hazard), positives))
    if args.handwritten:  # #35: BelBazaar-style listings written from test alerts
        listings = handwritten_queries(Path(args.handwritten))
        texts = [x["query"] for x in listings]
        report.update(handwritten_metrics(
            listings, matcher_results(Path(args.matcher), Path(args.index), texts),
            bl.bm25_rank(texts, documents), report["matcher_verdict_threshold"]))

    production_rows = None
    if args.production:  # train.yml passes the bundle tagged stage=production (#59)
        matcher_dir = bundle_root(Path(args.production)) / "matcher"
        production_rows = to_rows(test_pairs, production_results(matcher_dir, documents, queries))
    report.update(compare_with_production(report, production_rows))
    if args.feedback:  # train.yml passes the newest officer_feedback version (#67)
        report.update(feedback_metrics(read_jsonl(Path(args.feedback) / "decisions.jsonl")))
    deploy = bool(report["deploy_flag"])

    out = Path(args.report)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "deploy.json").write_text(json.dumps(
        {"deploy": deploy, "verdict_threshold": report["matcher_verdict_threshold"],
         "production_found": production_rows is not None,
         "production_recall_at_10": report.get("production_recall_at_10"),
         "matcher_recall_at_10": report["matcher_recall_at_10"]}, indent=2), encoding="utf-8")
    (out / "country.json").write_text(json.dumps(country_table, indent=2), encoding="utf-8")
    if os.environ.get("MLFLOW_TRACKING_URI"):  # set by Azure ML inside a job
        import mlflow

        log_metrics_in_chunks(mlflow, {k: float(v) for k, v in report.items()
                                       if v is not None})
        mlflow.log_dict(country_table, "country.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
