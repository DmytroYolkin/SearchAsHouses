"""Hazard research (#113): train and score the hazard models on rolling time folds.

Why: the single test set (295 alerts of the last 30 days) is too small to show a 5-point
macro-F1 gap over 16 labels; its bootstrap interval is about +-5 points itself. More test
periods give a steadier estimate.

Folds: fold 0 is the official split of build_pairs (alerts of the last 30 days + their twins).
Fold k (1..4) applies the same rule k x 30 days earlier: only alerts published up to that date
are used, the last 30 days of them (+ twins: same brand + model or barcode) are the test
window, everything before is training. So every fold trains only on the past.

Per fold this script saves (results/<fold>.json, no alert texts):
  - labels and the label map of the fold's training alerts (the train_hazard rule)
  - targets of the validation part (random 15% of the training alerts, seed 42) and the test
  - probabilities of MiniLM (train_hazard.py, default settings) and TF-IDF + LR (fitted on the
    other 85%, as in evaluate) for the validation part and the test window
The notebook 02_hazard_research.ipynb reads those files: thresholds, F1, hybrid, intervals.

With --test-pairs it also scores both fold 0 models on the listing views of fold 0's test
alerts (EN/NL/FR seller-like titles and descriptions: what /screen sees) -> results/views0.json.

Run from searchashouses/ (laptop CPU, about 10-20 min per MiniLM training; no Azure):
  python notebooks/hazard_research.py --validated <validate_alerts output> \
      --documents <build_pairs documents> --work <scratch folder> [--folds 0 1 2 3 4] \
      [--test-pairs <build_pairs test output>]
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]  # searchashouses/
COMPONENTS = PROJECT / "azureml" / "components"
for name in ("train_hazard", "build_pairs", "evaluate"):
    sys.path.insert(0, str(COMPONENTS / name / "src"))

import baselines as bl  # noqa: E402
import build_pairs as bp  # noqa: E402
import hazard_labels as hl  # noqa: E402

RESULTS = Path(__file__).with_name("hazard_research")
TEST_DAYS = 30
VAL_SHARE, SEED = 0.15, 42


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fold_documents(alerts: list[dict], documents: list[dict], fold: int) -> list[dict]:
    """The documents (same order as build_pairs wrote them) with the fold's split.

    Fold 0 keeps build_pairs' own split. Fold k only keeps alerts published up to
    (newest date - k x 30 days) and splits them with build_pairs' rule.
    """
    if fold == 0:
        return documents
    newest = date.fromisoformat(max(a["publication_date"] for a in alerts if
                                    a.get("publication_date")))
    end = (newest - timedelta(days=TEST_DAYS * fold)).isoformat()
    kept = [a for a in alerts if (a.get("publication_date") or "") <= end]
    train, test, _ = bp.split_by_time(kept, TEST_DAYS)
    split = {a["alert_id"]: "train" for a in train} | {a["alert_id"]: "test" for a in test}
    return [dict(d, split=split[d["alert_id"]]) for d in documents if d["alert_id"] in split]


def hazard_probs(model_dir: Path, texts: list[str]) -> list[list[float]]:
    import evaluate as ev  # needs torch + transformers

    return ev.hazard_probs(model_dir, texts)[0]


def run_fold(fold: int, alerts: list[dict], documents: list[dict], work: Path) -> dict:
    docs = fold_documents(alerts, documents, fold)
    folder = work / f"fold{fold}"
    (folder / "documents").mkdir(parents=True, exist_ok=True)
    with (folder / "documents" / "alerts.jsonl").open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    train = [d for d in docs if d["split"] == "train"]
    test = [d for d in docs if d["split"] == "test"]
    print(f"fold {fold}: {len(train)} train, {len(test)} test alerts "
          f"({min(d['publication_date'] for d in test)} .. "
          f"{max(d['publication_date'] for d in test)})", flush=True)

    model_dir = folder / "minilm"
    if not (model_dir / "head.pt").exists():
        started = time.time()
        subprocess.run([sys.executable, str(COMPONENTS / "train_hazard" / "src" /
                                            "train_hazard.py"),
                        "--documents", str(folder / "documents"), "--output", str(model_dir)],
                       check=True)
        print(f"fold {fold}: MiniLM trained in {time.time() - started:.0f} s", flush=True)
    config = json.loads((model_dir / "hazard_config.json").read_text(encoding="utf-8"))
    labels, mapping = config["labels"], config["label_map"]
    fit, val = hl.split_validation(train, VAL_SHARE, SEED)  # the same parts as train_hazard

    def targets(rows):
        return [hl.encode(d["risk_types"], labels, mapping) for d in rows]

    minilm = hazard_probs(model_dir, [d["text"] for d in val + test])
    tfidf = bl.tfidf_lr([d["text"] for d in fit], targets(fit), [d["text"] for d in val + test])
    n = len(val)
    return {"fold": fold, "labels": labels, "label_map": mapping,
            "minilm_thresholds": [config["thresholds"][label] for label in labels],
            "train_alerts": len(train), "test_ids": [d["alert_id"] for d in test],
            "test_dates": [d["publication_date"] for d in test],
            "test_categories": [d.get("category") for d in test],
            "y_val": targets(val), "y_test": targets(test),
            "minilm_val": minilm[:n], "minilm_test": minilm[n:],
            "tfidf_val": tfidf[:n], "tfidf_test": tfidf[n:]}


# ---- analysis (used by 02_hazard_research.ipynb) ----
MODELS = ("tfidf", "minilm", "hybrid")
MIN_POSITIVES = 10  # "frequent" labels: at least this many test positives in the fold


def predictions(result: dict) -> dict:
    """model -> (test probabilities, thresholds). TF-IDF and the hybrid (mean of the two
    models' probabilities) get thresholds tuned on the validation part, like the model."""
    import metrics as m

    hybrid_val = [[(a + b) / 2 for a, b in zip(x, y)]
                  for x, y in zip(result["tfidf_val"], result["minilm_val"])]
    hybrid_test = [[(a + b) / 2 for a, b in zip(x, y)]
                   for x, y in zip(result["tfidf_test"], result["minilm_test"])]
    return {"tfidf": (result["tfidf_test"], m.tune_thresholds(result["tfidf_val"],
                                                              result["y_val"])),
            "minilm": (result["minilm_test"], result["minilm_thresholds"]),
            "hybrid": (hybrid_test, m.tune_thresholds(hybrid_val, result["y_val"]))}


def label_f1(probs, targets, thresholds, rows) -> tuple[list[float], list[int], tuple]:
    """F1 per label on the given rows, positives per label, and the micro counts."""
    f1s, positives, total = [], [], [0, 0, 0]
    for j, threshold in enumerate(thresholds):
        tp = fp = fn = 0
        for i in rows:
            predicted, actual = probs[i][j] >= threshold, targets[i][j] == 1
            tp += predicted and actual
            fp += predicted and not actual
            fn += actual and not predicted
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        positives.append(tp + fn)
        total = [total[0] + tp, total[1] + fp, total[2] + fn]
    return f1s, positives, tuple(total)


def scores(probs, targets, thresholds, rows, frequent: list[int]) -> dict:
    """macro-F1 over all labels (the evaluate definition), over labels with a test positive,
    over the fold's frequent labels, and micro-F1."""
    f1s, positives, (tp, fp, fn) = label_f1(probs, targets, thresholds, rows)
    present = [f for f, n in zip(f1s, positives) if n]
    return {"macro_f1": sum(f1s) / len(f1s),
            "macro_f1_present": sum(present) / len(present) if present else 0.0,
            "macro_f1_frequent": sum(f1s[j] for j in frequent) / len(frequent),
            "micro_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0}


def frequent_labels(result: dict, min_positives: int = MIN_POSITIVES) -> list[int]:
    counts = [sum(t[j] for t in result["y_test"]) for j in range(len(result["labels"]))]
    return [j for j, n in enumerate(counts) if n >= min_positives]


def fold_table(results: list[dict]) -> list[dict]:
    """One row per fold and model with the four scores."""
    rows = []
    for result in results:
        frequent = frequent_labels(result)
        everything = range(len(result["y_test"]))
        for model, (probs, thresholds) in predictions(result).items():
            rows.append({"fold": result["fold"], "model": model,
                         "test_alerts": len(result["y_test"]),
                         **scores(probs, result["y_test"], thresholds, everything, frequent)})
    return rows


def bootstrap_gaps(results: list[dict], model: str, base: str = "tfidf", metric="macro_f1",
                   rounds: int = 1000, seed: int = 0) -> dict:
    """95% interval of the mean over folds of (model - base), resampling the test alerts of
    every fold with replacement. Also the share of rounds with a gap of at least 5 points."""
    import random

    rng = random.Random(seed)
    prepared = [(predictions(r), r["y_test"], frequent_labels(r)) for r in results]

    def gap(rows_per_fold):
        total = 0.0
        for (preds, targets, frequent), rows in zip(prepared, rows_per_fold):
            a = scores(preds[model][0], targets, preds[model][1], rows, frequent)[metric]
            b = scores(preds[base][0], targets, preds[base][1], rows, frequent)[metric]
            total += a - b
        return 100 * total / len(prepared)

    point = gap([range(len(t)) for _, t, _ in prepared])
    gaps = sorted(gap([[rng.randrange(len(t)) for _ in t] for _, t, _ in prepared])
                  for _ in range(rounds))
    return {"model": model, "metric": metric, "gap_points": point,
            "low": gaps[int(0.025 * rounds)], "high": gaps[int(0.975 * rounds) - 1],
            "share_at_least_5": sum(g >= 5 for g in gaps) / rounds}


# ---- listing views (what /screen sees) ----
def run_views(documents: list[dict], test_pairs: Path, work: Path) -> dict:
    """Both models on the listing views of fold 0's test alerts (build_pairs `test` output:
    seller-like titles and descriptions in EN, NL and FR; normal listings left out).

    Same models as fold 0: MiniLM trained in run_fold, TF-IDF + LR fitted on the same 85%
    of the training alerts. Saves probabilities, targets, language and view, no texts.
    """
    fold0 = json.loads((RESULTS / "fold0.json").read_text(encoding="utf-8"))
    labels, mapping = fold0["labels"], fold0["label_map"]
    by_id = {d["alert_id"]: d for d in documents}
    queries = [q for q in read_jsonl(test_pairs / "pairs.jsonl") if q.get("label") == 1]
    train = [d for d in documents if d["split"] == "train"]
    fit, _ = hl.split_validation(train, VAL_SHARE, SEED)
    texts = [q["query"] for q in queries]
    return {"alert_ids": [q["alert_id"] for q in queries],
            "lang": [q["lang"] for q in queries], "view": [q["view"] for q in queries],
            "y_test": [hl.encode(by_id[q["alert_id"]]["risk_types"], labels, mapping)
                       for q in queries],
            "minilm_test": hazard_probs(work / "fold0" / "minilm", texts),
            "tfidf_test": bl.tfidf_lr([d["text"] for d in fit],
                                      [hl.encode(d["risk_types"], labels, mapping)
                                       for d in fit], texts)}


def view_predictions(fold0: dict, views: dict) -> dict:
    """model -> (view probabilities, thresholds); thresholds from fold 0's validation part."""
    hybrid = [[(a + b) / 2 for a, b in zip(x, y)]
              for x, y in zip(views["tfidf_test"], views["minilm_test"])]
    thresholds = {model: t for model, (_, t) in predictions(fold0).items()}
    return {"tfidf": (views["tfidf_test"], thresholds["tfidf"]),
            "minilm": (views["minilm_test"], thresholds["minilm"]),
            "hybrid": (hybrid, thresholds["hybrid"])}


def view_groups(views: dict) -> dict:
    """Group name -> row numbers: all views, per language, NL + FR, per view kind."""
    n = range(len(views["lang"]))
    groups = {"all": list(n)}
    for lang in ("en", "nl", "fr"):
        groups[lang] = [i for i in n if views["lang"][i] == lang]
    groups["nl+fr"] = groups["nl"] + groups["fr"]
    for kind in ("title", "description"):
        groups[kind] = [i for i in n if views["view"][i] == kind]
    return groups


def view_table(fold0: dict, views: dict) -> list[dict]:
    """One row per group and model with the four scores."""
    preds = view_predictions(fold0, views)
    frequent = frequent_labels({"y_test": views["y_test"], "labels": fold0["labels"]})
    return [{"group": name, "views": len(rows), "model": model,
             **scores(probs, views["y_test"], thresholds, rows, frequent)}
            for name, rows in view_groups(views).items()
            for model, (probs, thresholds) in preds.items()]


def view_bootstrap(fold0: dict, views: dict, model: str, group: str = "all",
                   rounds: int = 1000, seed: int = 0) -> dict:
    """95% interval of (model - TF-IDF) macro-F1 points on a group of views. Each round
    resamples the test alerts with replacement and keeps all their views together."""
    import random

    rng = random.Random(seed)
    preds = view_predictions(fold0, views)
    frequent = frequent_labels({"y_test": views["y_test"], "labels": fold0["labels"]})
    keep = set(view_groups(views)[group])
    rows_of = {}
    for i, alert in enumerate(views["alert_ids"]):
        if i in keep:
            rows_of.setdefault(alert, []).append(i)
    alerts = sorted(rows_of)

    def macro(name, rows):
        probs, thresholds = preds[name]
        return scores(probs, views["y_test"], thresholds, rows, frequent)["macro_f1"]

    def gap(rows):
        return 100 * (macro(model, rows) - macro("tfidf", rows))

    point = gap([i for a in alerts for i in rows_of[a]])
    gaps = sorted(gap([i for _ in alerts for i in rows_of[rng.choice(alerts)]])
                  for _ in range(rounds))
    return {"model": model, "group": group, "alerts": len(alerts), "gap_points": point,
            "low": gaps[int(0.025 * rounds)], "high": gaps[int(0.975 * rounds) - 1],
            "share_at_least_5": sum(g >= 5 for g in gaps) / rounds}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--validated", type=Path, required=True, help="validate_alerts output")
    parser.add_argument("--documents", type=Path, required=True, help="build_pairs documents")
    parser.add_argument("--work", type=Path, required=True, help="scratch folder (models)")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--test-pairs", type=Path,
                        help="build_pairs test output: also score fold 0's listing views")
    args = parser.parse_args()
    alerts = read_jsonl(args.validated / "alerts.jsonl")
    documents = read_jsonl(args.documents / "alerts.jsonl")
    RESULTS.mkdir(exist_ok=True)
    for fold in args.folds:
        result = run_fold(fold, alerts, documents, args.work)
        (RESULTS / f"fold{fold}.json").write_text(json.dumps(result), encoding="utf-8")
    if args.test_pairs:
        views = run_views(documents, args.test_pairs, args.work)
        (RESULTS / "views0.json").write_text(json.dumps(views), encoding="utf-8")


if __name__ == "__main__":
    main()
