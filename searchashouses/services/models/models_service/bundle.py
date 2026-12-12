"""Loads a searchashouses-bundle folder and answers the two model questions (#38).

Bundle folder (made by register_bundle, #29):
    matcher/        SentenceTransformer that turns a text into a 384-number vector
    index/          alerts.faiss (alert vectors) + alerts.jsonl (row -> alert reference)
    hazard/         encoder/ + head.pt + hazard_config.json (labels, thresholds)
    reranker/       optional (#70): cross_encoder/ + reranker_config.json of train_reranker (#69)
    bundle.json     model name, parts, tags (git_commit, verdict_threshold, ...)

The model parts are plain functions (encode, hazard_probs, rerank), so the tests can pass tiny
fake models and the real ones load only in from_folder().

Re-ranker (#70): FAISS gives the top alerts by matcher cosine; the re-ranker reads the listing
next to each alert text (cross-encoder) and adds the barcode/brand/model features and the cosine,
with train_reranker's own code (reranker_model.py), so serving scores exactly like training.
The candidates come back in re-ranked order with both scores. The verdict still uses the best
COSINE (top_score): evaluate calibrated the verdict threshold on the cosine, and the re-ranker
score is on another scale. The re-ranker only changes which alerts are shown first.
Depth: training re-ordered the top 20, but 20 cross-encoder passes take ~2.0 s (p95 2.2 s) on
the 2 threads of a pod, over the /screen target of 2 s; the top 10 (what the gateway asks for)
take ~1.0 s (p95 1.1 s). So the service re-ranks max(k, 10) by default (RERANK_CANDIDATES).
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import faiss
import numpy as np

HERE = Path(__file__).resolve().parent
PRIVATE_FIELDS = ("text", "barcodes")  # in the index references for the re-ranker; not returned
SERVE_DEPTH = 10  # candidates re-ranked by default: 20 (as in training) is too slow on 2 CPUs


def add_component_code(*names: str) -> None:
    """Make pipeline modules importable: copied into the image (Dockerfile) or the repo folders."""
    for folder in [HERE.parent / "components"] + [  # .parent of / is /, so this works in the image
            HERE.parent.parent.parent / "azureml" / "components" / name / "src" for name in names]:
        if folder.is_dir() and str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


@dataclass
class Bundle:
    encode: Callable[[list[str]], np.ndarray]  # texts -> one vector per text
    hazard_probs: Callable[[list[str]], list[list[float]]]  # texts -> probability per label
    index: faiss.Index
    references: list[dict]  # row i of the index -> alert_id, category, risk_types, ...
    labels: list[str]
    thresholds: dict  # label -> decision threshold
    tags: dict = field(default_factory=dict)
    version: str = "unknown"
    index_folder: Path | None = None  # where reload_index() reads the index again (#66)
    index_info: dict = field(default_factory=dict)  # index_info.json of the last refresh (#66)
    # (listing text, candidate references, cosines) -> one re-ranker score per candidate (#70)
    rerank: Callable[[str, list[dict], list[float]], list[float]] | None = None
    reranker_info: dict | None = None  # base model, weights, depth: for /model-info
    rerank_depth: int = SERVE_DEPTH  # FAISS candidates the re-ranker re-orders (at least k)

    def reload_index(self) -> dict:
        """Read the index again from index_folder, after the refresh-index CronJob added alerts.

        The CronJob only appends rows, so swapping references first and the index second never
        maps a row to the wrong alert.
        """
        if self.index_folder is None:
            raise RuntimeError("this bundle was not loaded from a folder")
        index, references, info = read_index(self.index_folder)
        self.references, self.index, self.index_info = references, index, info
        return {"alerts": index.ntotal, **info}

    def candidates(self, text: str, k: int = 20) -> dict:
        """The k best alerts for the text: {"candidates", "top_score", "reranked"}.

        Without a re-ranker: the k nearest alerts by cosine (`score`). With one: the top
        max(k, rerank_depth) by cosine, re-ordered by `rerank_score`, cut to k.
        top_score = the best cosine of the whole search, also when the re-ranker moved that
        alert down: the gateway's verdict threshold was calibrated on it.
        """
        depth = max(k, self.rerank_depth) if self.rerank else k
        vectors = np.asarray(self.encode([text]), dtype="float32")
        faiss.normalize_L2(vectors)  # unit length: inner product = cosine similarity
        scores, rows = self.index.search(vectors, min(depth, self.index.ntotal))
        found = [{**self.references[row], "score": round(float(score), 4)}
                 for row, score in zip(rows[0], scores[0]) if row >= 0]
        top_score = found[0]["score"] if found else None
        reranked = False
        if self.rerank and found and all(c.get("text") for c in found):
            # An index without alert texts (bundles before #70) keeps the plain cosine order.
            values = self.rerank(text, found, [c["score"] for c in found])
            for candidate, value in zip(found, values):
                candidate["rerank_score"] = round(float(value), 4)
            found.sort(key=lambda c: c["rerank_score"], reverse=True)
            reranked = True
        shown = [{key: value for key, value in c.items() if key not in PRIVATE_FIELDS}
                 for c in found[:k]]
        return {"candidates": shown, "top_score": top_score, "reranked": reranked}

    def hazards(self, text: str) -> list[dict]:
        """Every risk type with its probability, threshold and whether it passes the threshold."""
        probs = self.hazard_probs([text])[0]
        result = [{"risk_type": label, "score": round(p, 4),
                   "threshold": self.thresholds[label], "predicted": p >= self.thresholds[label]}
                  for label, p in zip(self.labels, probs)]
        return sorted(result, key=lambda r: r["score"], reverse=True)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_index(folder: Path) -> tuple[faiss.Index, list[dict], dict]:
    """(index, references, refresh info) of an index folder; info is {} before the first refresh."""
    info_path = folder / "index_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    return faiss.read_index(str(folder / "alerts.faiss")), read_jsonl(folder / "alerts.jsonl"), info


def load_matcher(folder: Path):
    """encode() of the trained matcher (normalized vectors)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(folder), device="cpu")
    return lambda texts: model.encode(texts, normalize_embeddings=True)


def load_hazard(folder: Path):
    """hazard_probs() of the trained classifier: encoder + mean pooling + linear head + sigmoid."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    config = json.loads((folder / "hazard_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(folder / "encoder"))
    encoder = AutoModel.from_pretrained(str(folder / "encoder")).eval()
    head = torch.nn.Linear(encoder.config.hidden_size, len(config["labels"]))
    head.load_state_dict(torch.load(folder / "head.pt"))
    head.eval()

    def hazard_probs(texts):
        with torch.no_grad():
            enc = tokenizer(texts, padding=True, truncation=True,
                            max_length=config["max_length"], return_tensors="pt")
            tokens = encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            return torch.sigmoid(head(pooled)).tolist()

    return hazard_probs, config


def rerank_function(model) -> Callable[[str, list[dict], list[float]], list[float]]:
    """rerank() around a loaded train_reranker model: the same score() as in training (#69).

    The references carry what training read from the validated alerts and the documents: text
    (the alert text), barcodes, brand and model.
    """
    import reranker_model as rm

    def rerank(text: str, alerts: list[dict], cosines: list[float]) -> list[float]:
        return rm.score(model, text, alerts, [a["text"] for a in alerts], cosines)

    return rerank


def load_reranker(folder: Path):
    """(rerank, info) of the bundle's reranker/ folder (cross_encoder/ + reranker_config.json)."""
    add_component_code("train_reranker")
    import reranker_model as rm

    config = json.loads((folder / "reranker_config.json").read_text(encoding="utf-8"))
    info = {"model": f"{config.get('base_model')}@{str(config.get('base_revision'))[:7]}",
            "trained_on_top": config.get("candidates", 20), "weights": config.get("weights")}
    return rerank_function(rm.load(folder)), info


def from_folder(folder: Path, version: str = "unknown", index_folder: Path | None = None,
                rerank_depth: int | None = None) -> Bundle:
    """Load a real bundle folder (needs torch, transformers and sentence-transformers).

    index_folder: the FAISS index somewhere else than <bundle>/index, e.g. on a Kubernetes
    PersistentVolume (#51), where the refresh-index CronJob can add new alerts (#66).
    rerank_depth: candidates the re-ranker re-orders; None = SERVE_DEPTH (10), 0 = re-ranker
    off (plain cosine order, e.g. if it is too slow). A bundle without reranker/ never re-ranks.
    """
    folder = Path(folder)
    index_folder = Path(index_folder) if index_folder else folder / "index"
    hazard_probs, config = load_hazard(folder / "hazard")
    manifest = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
    index, references, info = read_index(index_folder)
    rerank, reranker_info = None, None
    if (folder / "reranker").is_dir() and rerank_depth != 0:
        rerank, reranker_info = load_reranker(folder / "reranker")
        reranker_info["candidates"] = rerank_depth or SERVE_DEPTH
    return Bundle(encode=load_matcher(folder / "matcher"), hazard_probs=hazard_probs,
                  index=index, references=references,
                  labels=config["labels"], thresholds=config["thresholds"],
                  tags=manifest.get("tags", {}), version=version,
                  index_folder=index_folder, index_info=info, rerank=rerank,
                  reranker_info=reranker_info,
                  rerank_depth=reranker_info["candidates"] if reranker_info else SERVE_DEPTH)
