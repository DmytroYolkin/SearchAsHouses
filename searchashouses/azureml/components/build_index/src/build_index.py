"""build_index (#23): embeds every alert with the trained matcher and saves a FAISS index.

Inputs: the matcher model folder (train_matcher) and the `documents` output of build_pairs
(alerts.jsonl: alert_id, text, split, category, risk_types, ...). Every alert goes into the index,
test alerts too: a test listing must be able to find its alert.

Index: faiss.IndexFlatIP on normalized vectors, so the inner product is the cosine similarity.
"Flat" = exact search over all vectors; 12,135 alerts x 384 numbers is only about 18 MB, so an
approximate index would save nothing.

Output folder: alerts.faiss (the index) and alerts.jsonl (row i of the index -> alert reference:
alert_id, category, risk_types, publication_date), plus index_config.json.
"""

import argparse
import json
import os
from pathlib import Path

import faiss
import numpy as np

REFERENCE_FIELDS = ("alert_id", "category", "risk_types", "publication_date")


def build(texts: list[str], encode) -> faiss.IndexFlatIP:
    """Index of the normalized vectors of `texts`; encode(texts) -> 2-D float array."""
    vectors = np.asarray(encode(texts), dtype="float32")
    faiss.normalize_L2(vectors)  # unit length: inner product = cosine similarity
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def search(index, references: list[dict], queries: list[str], encode, k: int = 10):
    """Top k (alert_id, score) per query, best first."""
    vectors = np.asarray(encode(queries), dtype="float32")
    faiss.normalize_L2(vectors)
    scores, rows = index.search(vectors, min(k, index.ntotal))
    return [[(references[r]["alert_id"], float(s)) for r, s in zip(row, score) if r >= 0]
            for row, score in zip(rows, scores)]


def save(index, references: list[dict], folder: Path, config: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(folder / "alerts.faiss"))
    with (folder / "alerts.jsonl").open("w", encoding="utf-8") as handle:
        for reference in references:
            handle.write(json.dumps(reference, ensure_ascii=False) + "\n")
    (folder / "index_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def load(folder: Path):
    """(index, references) as saved by save()."""
    index = faiss.read_index(str(folder / "alerts.faiss"))
    with (folder / "alerts.jsonl").open(encoding="utf-8") as handle:
        references = [json.loads(line) for line in handle]
    return index, references


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matcher", required=True, help="model folder of train_matcher")
    parser.add_argument("--documents", required=True, help="build_pairs documents folder")
    parser.add_argument("--index", required=True, help="output folder")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer  # only here: tests use a fake encoder

    model = SentenceTransformer(args.matcher, device="cpu")
    with (Path(args.documents) / "alerts.jsonl").open(encoding="utf-8") as handle:
        documents = [json.loads(line) for line in handle]

    def encode(texts):
        return model.encode(texts, batch_size=64, normalize_embeddings=True)

    index = build([d["text"] for d in documents], encode)
    references = [{field: d.get(field) for field in REFERENCE_FIELDS} for d in documents]
    config = {"alerts": index.ntotal, "dimension": index.d, "metric": "cosine (IndexFlatIP)",
              "matcher": json.loads((Path(args.matcher) / "matcher_config.json").read_text())}
    save(index, references, Path(args.index), config)

    # Self-check: every alert's own text must find that alert first.
    sample = documents[:200]
    top = search(index, references, [d["text"] for d in sample], encode, k=1)
    self_top1 = sum(t[0][0] == d["alert_id"] for t, d in zip(top, sample)) / len(sample)
    metrics = {"alerts_indexed": index.ntotal, "dimension": index.d, "self_top1": self_top1}
    if os.environ.get("MLFLOW_TRACKING_URI"):  # set by Azure ML inside a job; not on a laptop
        import mlflow

        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
