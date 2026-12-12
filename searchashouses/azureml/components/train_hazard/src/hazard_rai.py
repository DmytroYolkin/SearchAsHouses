"""The hazard classifier in the format of the Azure ML Responsible AI dashboard (#73).

Why a tabular view of a text model: Microsoft removed the RAI text component (rai_text_insights)
from the azureml registry in August 2025 (azureml-assets PR #4376). Only the tabular components
are left (rai_tabular_insight_constructor, _erroranalysis, _explanation, _insight_gather,
_score_card, version 0.22.0). They need:
- a binary or multiclass classifier, saved as an MLflow model in the sklearn flavour (the
  constructor unwraps that flavour to the Python object) with predict() and predict_proba();
- a train and a test table (MLTable or Parquet) of numeric or categorical columns + the target.

So the multi-label classifier is shown one risk type at a time (default Chemical: 41% of the
test alerts). HazardLabelModel.predict_proba(table) runs the classifier on the `text` column and
returns [P(no label), P(label)]; predict() applies the label's own threshold from
hazard_config.json, as the models service does. The other columns (language, view, category,
origin, words) are only there for the error analysis and the cohorts; the model ignores them.

The model files (encoder/, head.pt, hazard_config.json) travel inside the pickled object as
bytes, so the MLflow folder holds everything; on the first prediction they are written to a
temporary folder and loaded with torch + transformers.

Commands (run from searchashouses/):
  python azureml/components/train_hazard/src/hazard_rai.py model --hazard <bundle>/hazard \
      --label Chemical --output <folder>          # MLflow model folder, then az ml model create
  python azureml/components/train_hazard/src/hazard_rai.py data --documents <build_pairs docs> \
      --test <build_pairs test> --label Chemical --train-table <folder> --test-table <folder>
  python azureml/components/train_hazard/src/hazard_rai.py scorecard --model <MLflow folder> \
      --test-table <folder> --config azureml/pipelines/rai_scorecard.json --output <folder>
"""

import argparse
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

import hazard_labels as hl

DEFAULT_LABEL = "Chemical"
TARGET = "target"  # 1 = the alert behind the text has the label's risk type
FEATURES = ["text", "language", "view", "category", "origin", "words"]
CATEGORICAL = ["text", "language", "view", "category", "origin"]  # strings must be categorical
MIN_COHORT_ALERTS = 10  # categories / origin countries with fewer test alerts -> "Other" (#72)
# Training alerts in the train table. The dashboard only uses it for data balance, which
# compares every pair of values of each categorical column over train + test: with the
# text column that grows with the square of the number of texts (1,933 texts > 1 h, #74).
TRAIN_ROWS = 50
SEED = 42
MODEL_FILES = ("hazard_config.json", "head.pt", "encoder/")
MLTABLE = """paths:
  - file: ./data.jsonl
transformations:
  - read_json_lines:
      encoding: utf8
      include_path_column: false
"""
# Installed by the RAI components (use_model_dependency: true) next to their own packages:
# only what the model adds. CPU wheel of torch (the default wheel pulls ~2 GB of CUDA).
# The registry's responsibleai-tabular environment runs Python 3.10 (its GitHub spec says 3.11),
# so these are the newest versions with 3.10 wheels: torch 2.15 and transformers >= 5.21 need
# 3.11 (first Azure run: "No matching distribution found for torch==2.15.0+cpu"). Checked: the
# bundle's classifier (saved with torch 2.15 / transformers 5.24.1) gives the same predictions.
CONDA_ENV = {
    "name": "hazard-rai",
    "channels": ["conda-forge"],
    "dependencies": ["pip", {"pip": [
        "--extra-index-url https://download.pytorch.org/whl/cpu",
        "torch==2.14.1+cpu",
        "transformers==5.20.2",
    ]}],
}


class HazardLabelModel:
    """One risk type of the hazard classifier as a binary sklearn-style classifier."""

    def __init__(self, files: dict[str, bytes], label: str):
        config = json.loads(files["hazard_config.json"].decode("utf-8"))
        if label not in config["labels"]:
            raise ValueError(f"{label!r} is not a label of this classifier: {config['labels']}")
        self.files = files  # relative path -> bytes
        self.label = label
        self.labels = config["labels"]
        self.threshold = float(config["thresholds"][label])
        self.max_length = int(config["max_length"])
        self.classes_ = [0, 1]
        self._scorer = None  # texts -> P(label); loaded on first use, never pickled
        self._cache: dict[str, float] = {}  # the dashboard asks for the same rows several times

    @classmethod
    def from_folder(cls, folder: Path, label: str = DEFAULT_LABEL) -> "HazardLabelModel":
        """Read a train_hazard output folder (or a bundle's hazard/) into memory."""
        files = {}
        for path in sorted(Path(folder).rglob("*")):
            relative = path.relative_to(folder).as_posix()
            if path.is_file() and relative.startswith(MODEL_FILES):
                files[relative] = path.read_bytes()
        missing = [f for f in ("hazard_config.json", "head.pt") if f not in files]
        if missing or not any(f.startswith("encoder/") for f in files):
            raise FileNotFoundError(f"{folder} is not a hazard model folder (missing {missing})")
        return cls(files, label)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_scorer"], state["_cache"] = None, {}
        return state

    def fit(self, X=None, y=None):  # noqa: N803 (sklearn names): already trained
        return self

    def _load(self):
        """Write the files to a temporary folder and build texts -> P(label) with torch."""
        import torch
        from transformers import AutoModel, AutoTokenizer

        folder = Path(tempfile.mkdtemp(prefix="hazard-rai-"))
        for relative, data in self.files.items():
            (folder / relative).parent.mkdir(parents=True, exist_ok=True)
            (folder / relative).write_bytes(data)
        tokenizer = AutoTokenizer.from_pretrained(str(folder / "encoder"))
        encoder = AutoModel.from_pretrained(str(folder / "encoder")).eval()
        head = torch.nn.Linear(encoder.config.hidden_size, len(self.labels))
        head.load_state_dict(torch.load(folder / "head.pt"))
        head.eval()
        column = self.labels.index(self.label)

        def scorer(texts: list[str]) -> list[float]:
            probs = []
            with torch.no_grad():
                for start in range(0, len(texts), 64):
                    enc = tokenizer(texts[start:start + 64], padding=True, truncation=True,
                                    max_length=self.max_length, return_tensors="pt")
                    tokens = encoder(**enc).last_hidden_state
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1.0)
                    probs += torch.sigmoid(head(pooled))[:, column].tolist()
            return probs

        return scorer

    def _texts(self, X) -> list[str]:  # noqa: N803
        """The `text` column of a DataFrame (or of a 2-D array in FEATURES order)."""
        if hasattr(X, "columns"):
            return [str(t) for t in X["text"]]
        return [str(row[FEATURES.index("text")]) for row in X]

    def _positive(self, X) -> list[float]:  # noqa: N803
        texts = self._texts(X)
        new = sorted({t for t in texts if t not in self._cache})
        if new:
            if self._scorer is None:
                self._scorer = self._load()
            self._cache.update(zip(new, self._scorer(new)))
        return [self._cache[t] for t in texts]

    def predict_proba(self, X):  # noqa: N803
        import numpy as np

        positive = np.array(self._positive(X), dtype=float)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X):  # noqa: N803
        import numpy as np

        return (np.array(self._positive(X)) >= self.threshold).astype(int)


def save_mlflow_model(model: "HazardLabelModel", output: Path) -> None:
    """MLflow sklearn-flavour folder; this file goes along as code, so the pickle can load.

    Plain pickle, not cloudpickle: the pickle then names the class `hazard_rai.HazardLabelModel`
    (found in the model's code/ folder) and holds only bytes, strings and numbers, so it loads
    with any cloudpickle version. The model must be made from the imported module, not from
    __main__ (a class of __main__ would be pickled by value; main() takes care of that).
    """
    if type(model).__module__ != "hazard_rai":
        raise TypeError("make the model with hazard_rai.HazardLabelModel, not from __main__")
    import mlflow.sklearn

    mlflow.sklearn.save_model(model, str(output), conda_env=CONDA_ENV,
                              code_paths=[str(Path(__file__).with_name("hazard_rai.py")),
                                          str(Path(__file__).with_name("hazard_labels.py"))],
                              serialization_format="pickle")
    drop_mlflow_pin(Path(output))


def drop_mlflow_pin(folder: Path) -> None:
    """Remove the `mlflow==<version>` line MLflow adds to conda.yaml and requirements.txt.

    The RAI environment brings its own (patched) MLflow; installing this one over it with
    use_model_dependency would change the components' own environment.
    """
    for name in ("conda.yaml", "requirements.txt"):
        path = folder / name
        lines = path.read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines if not line.strip().lstrip("- ").startswith("mlflow==")]
        path.write_text("\n".join(kept) + "\n", encoding="utf-8", newline="\n")


def read_jsonl(folder: Path) -> list[dict]:
    rows = []
    for path in sorted(Path(folder).glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def keep_common(values: list, min_count: int, other: str = "Other") -> dict:
    """value -> itself when it occurs >= min_count times, else `other`."""
    counts = Counter(values)
    return {v: v if counts[v] >= min_count else other for v in counts}


def rai_tables(documents: list[dict], test_pairs: list[dict], label: str = DEFAULT_LABEL,
               train_rows: int = TRAIN_ROWS, seed: int = SEED,
               min_alerts: int = MIN_COHORT_ALERTS) -> tuple[list[dict], list[dict]]:
    """(train, test) rows with FEATURES + TARGET for the RAI constructor.

    test  = every listing view of the test alerts (EN, NL, FR title + description), the texts
            the models service gets from the gateway; normal listings (no alert) are left out
    train = a random sample of the training alerts' own texts (English, view "alert")
    target = 1 when the alert has a risk type that train_hazard maps to `label`
    Cohorts: category and origin country of the alert; those with fewer than `min_alerts`
    test alerts become "Other", no country -> "unknown" (as evaluate's country metrics, #72).
    """
    train_docs = [d for d in documents if d["split"] == "train"]
    labels, mapping = hl.label_map(train_docs)  # the same rule train_hazard used
    if label not in labels:
        raise ValueError(f"{label!r} is not a classifier label: {labels}")
    fallback = hl.OTHER_LABEL if hl.OTHER_LABEL in labels else None
    by_id = {d["alert_id"]: d for d in documents}
    test_docs = [d for d in documents if d["split"] == "test"]
    category = keep_common([d.get("category") or "Other" for d in test_docs], min_alerts)
    origin = keep_common([d.get("country_of_origin") or "unknown" for d in test_docs],
                         min_alerts, other="other")

    def row(text: str, doc: dict, language: str, view: str) -> dict:
        wanted = {mapping.get(r, fallback) for r in doc.get("risk_types") or []}
        country = doc.get("country_of_origin") or "unknown"
        return {"text": text, "language": language, "view": view,
                "category": category.get(doc.get("category") or "Other", "Other"),
                "origin": "unknown" if country == "unknown" else origin.get(country, "other"),
                "words": len(text.split()), TARGET: int(label in wanted)}

    test = [row(p["query"], by_id[p["alert_id"]], p.get("lang", "en"), p["view"])
            for p in test_pairs if p.get("alert_id") and p["alert_id"] in by_id]
    sample = random.Random(seed).sample(train_docs, min(train_rows, len(train_docs)))
    train = [row(d["text"], d, "en", "alert") for d in sample]
    return train, test


# Scorecard (#74). The registry's rai_tabular_score_card reloads the saved dashboard with plain
# pickle in its own environment, which has neither this module nor torch (the other RAI steps load
# the model through MLflow and install its conda.yaml), so it fails with "No module named
# 'hazard_rai'". This is our own scorecard with the same content: metrics against targets, the
# metrics per group of the data explorer features, the largest gap between groups (fairness,
# kind "difference") and predefined cohorts. Settings come from rai_scorecard.json.
def binary_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    """Counts and accuracy/precision/recall/F1 of the positive class (0 when undefined)."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    rows = len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / rows if rows else 0.0
    return {"rows": rows, "positives": tp + fn, "accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1}


def meets(value: float, rule: str) -> bool:
    """Target rules of rai_scorecard.json: '>=0.7' or '<=0.1'."""
    if rule.startswith(">="):
        return value >= float(rule[2:])
    if rule.startswith("<="):
        return value <= float(rule[2:])
    raise ValueError(f"unknown target rule {rule!r} (use >= or <=)")


def scorecard(rows: list[dict], y_pred: list[int], config: dict) -> dict:
    """Everything the scorecard shows, from the test table rows and the model's predictions."""
    def metrics_where(keep) -> dict:
        pairs = [(r[TARGET], p) for r, p in zip(rows, y_pred) if keep(r)]
        return binary_metrics([t for t, _ in pairs], [p for _, p in pairs])

    overall = metrics_where(lambda r: True)
    targets = [{"metric": m, "value": overall[m], "target": rule, "met": meets(overall[m], rule)}
               for m, rule in config["targets"].items()]
    groups = {f: {v: metrics_where(lambda r, f=f, v=v: r[f] == v)
                  for v in sorted({r[f] for r in rows})} for f in config["features"]}
    fairness = []
    # Only groups with enough rows and positives: recall and precision of a group without the
    # label are 0 by definition, not a sign of unfairness.
    min_rows, min_positives = config["fairness"]["min_rows"], config["fairness"]["min_positives"]
    for feature in config["fairness"]["features"]:
        big = {v: m for v, m in groups[feature].items()
               if m["rows"] >= min_rows and m["positives"] >= min_positives}
        for metric in config["fairness"]["metrics"]:
            if len(big) < 2:
                continue
            best = max(big, key=lambda v: big[v][metric])
            worst = min(big, key=lambda v: big[v][metric])
            fairness.append({"feature": feature, "metric": metric, "best": best,
                             "worst": worst, "difference": big[best][metric] - big[worst][metric]})
    cohorts = {name: metrics_where(lambda r, c=column, v=value: r[c] == v)
               for name, column, value in config["cohorts"]}
    return {"model": config["model"], "summary": config["summary"], "overall": overall,
            "targets": targets, "groups": groups, "fairness": fairness, "cohorts": cohorts,
            "fairness_min_rows": min_rows, "fairness_min_positives": min_positives}


def scorecard_markdown(card: dict) -> str:
    """The scorecard as a Markdown page (shown under the job's outputs in studio)."""
    def row(name, m):
        return (f"| {name} | {m['rows']} | {m['positives']} | {m['accuracy']:.3f} | "
                f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |")

    head = ("| Group | Rows | Positives | Accuracy | Precision | Recall | F1 |\n"
            "|---|---|---|---|---|---|---|")
    lines = [f"# Scorecard: {card['model']}", "", card["summary"], "", "## Targets", "",
             "| Metric | Value | Target | Met |", "|---|---|---|---|"]
    lines += [f"| {t['metric']} | {t['value']:.3f} | {t['target']} | "
              f"{'yes' if t['met'] else 'no'} |" for t in card["targets"]]
    lines += ["", "## All test texts", "", head, row("all", card["overall"]),
              "", "## Cohorts", "", head]
    lines += [row(name, m) for name, m in card["cohorts"].items()]
    lines += ["", f"## Fairness (largest difference between groups with >= "
              f"{card['fairness_min_rows']} rows and >= {card['fairness_min_positives']} "
              "positives)", "",
              "| Feature | Metric | Best group | Worst group | Difference |",
              "|---|---|---|---|---|"]
    lines += [f"| {f['feature']} | {f['metric']} | {f['best']} | {f['worst']} | "
              f"{f['difference']:.3f} |" for f in card["fairness"]]
    for feature, values in card["groups"].items():
        lines += ["", f"## Per {feature}", "", head] + [row(v, m) for v, m in values.items()]
    return "\n".join(lines) + "\n"


def log_scorecard(card: dict) -> None:
    """Scorecard numbers as MLflow metrics, only inside Azure ML (as the other components)."""
    import os

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    import mlflow

    metrics = {f"scorecard_{m}": card["overall"][m]
               for m in ("accuracy", "precision", "recall", "f1")}
    for name, m in card["cohorts"].items():
        key = name.lower().replace(" ", "_")
        metrics.update({f"cohort_{key}_{k}": m[k] for k in ("recall", "precision", "f1")})
    for f in card["fairness"]:
        metrics[f"gap_{f['metric']}_{f['feature']}"] = f["difference"]
    mlflow.log_metrics(metrics)


def write_table(rows: list[dict], folder: Path) -> None:
    """data.jsonl + MLTable (one JSON object per line), the format validate_alerts also uses."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "data.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (folder / "MLTable").write_text(MLTABLE, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("model", help="hazard folder -> MLflow model folder for the RAI dashboard")
    m.add_argument("--hazard", type=Path, required=True,
                   help="train_hazard output or a bundle's hazard/ folder")
    m.add_argument("--label", default=DEFAULT_LABEL)
    m.add_argument("--output", type=Path, required=True)
    d = sub.add_parser("data", help="build_pairs outputs -> train and test MLTable folders")
    d.add_argument("--documents", type=Path, required=True)
    d.add_argument("--test", type=Path, required=True)
    d.add_argument("--label", default=DEFAULT_LABEL)
    d.add_argument("--train-rows", type=int, default=TRAIN_ROWS)
    d.add_argument("--train-table", type=Path, required=True)
    d.add_argument("--test-table", type=Path, required=True)
    c = sub.add_parser("scorecard", help="MLflow model + test table -> scorecard.md/.json")
    c.add_argument("--model", type=Path, required=True, help="MLflow model folder (model.pkl)")
    c.add_argument("--test-table", type=Path, required=True)
    c.add_argument("--config", type=Path, required=True, help="rai_scorecard.json")
    c.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "model":
        import hazard_rai  # this file as a module: the pickle must name hazard_rai, not __main__

        model = hazard_rai.HazardLabelModel.from_folder(args.hazard, args.label)
        hazard_rai.save_mlflow_model(model, args.output)
        print(f"saved {args.label} (threshold {model.threshold}) to {args.output}")
        return
    if args.command == "scorecard":
        import pickle

        import hazard_rai  # the pickle names this module

        with (args.model / "model.pkl").open("rb") as f:
            model = pickle.load(f)
        if not isinstance(model, hazard_rai.HazardLabelModel):
            raise TypeError(f"{args.model} does not hold a HazardLabelModel")
        rows = read_jsonl(args.test_table)
        y_pred = [int(p) for p in model.predict([[r[f] for f in FEATURES] for r in rows])]
        card = scorecard(rows, y_pred, json.loads(args.config.read_text(encoding="utf-8")))
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "scorecard.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
        (args.output / "scorecard.md").write_text(scorecard_markdown(card), encoding="utf-8")
        log_scorecard(card)
        print(scorecard_markdown(card))
        return
    train, test = rai_tables(read_jsonl(args.documents), read_jsonl(args.test), args.label,
                             args.train_rows)
    write_table(train, args.train_table)
    write_table(test, args.test_table)
    for name, rows in (("train", train), ("test", test)):
        positives = sum(r[TARGET] for r in rows)
        print(f"{name}: {len(rows)} rows, {positives} with {args.label}, "
              f"languages {dict(Counter(r['language'] for r in rows))}")


if __name__ == "__main__":
    sys.exit(main())
