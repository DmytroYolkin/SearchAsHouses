"""Loads a searchashouses-bundle folder and answers the two model questions (#38).

Bundle folder (made by register_bundle, #29):
    matcher/        SentenceTransformer that turns a text into a 384-number vector
    index/          alerts.faiss (alert vectors) + alerts.jsonl (row -> alert reference)
    hazard/         encoder/ + head.pt + hazard_config.json (labels, thresholds)
    bundle.json     model name, parts, tags (git_commit, verdict_threshold, ...)

The two model parts are plain functions (encode, hazard_probs), so the tests can pass tiny fake
models and the real ones load only in from_folder().
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import faiss
import numpy as np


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

    def candidates(self, text: str, k: int = 20) -> list[dict]:
        """The k alerts nearest to the text, best first, with their cosine similarity."""
        vectors = np.asarray(self.encode([text]), dtype="float32")
        faiss.normalize_L2(vectors)  # unit length: inner product = cosine similarity
        scores, rows = self.index.search(vectors, min(k, self.index.ntotal))
        return [{**self.references[row], "score": round(float(score), 4)}
                for row, score in zip(rows[0], scores[0]) if row >= 0]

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


def from_folder(folder: Path, version: str = "unknown", index_folder: Path | None = None) -> Bundle:
    """Load a real bundle folder (needs torch, transformers and sentence-transformers).

    index_folder: the FAISS index somewhere else than <bundle>/index, e.g. on a Kubernetes
    PersistentVolume (#51), where the refresh-index CronJob can add new alerts (#66).
    """
    folder = Path(folder)
    index_folder = Path(index_folder) if index_folder else folder / "index"
    hazard_probs, config = load_hazard(folder / "hazard")
    manifest = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
    index, references, info = read_index(index_folder)
    return Bundle(encode=load_matcher(folder / "matcher"), hazard_probs=hazard_probs,
                  index=index, references=references,
                  labels=config["labels"], thresholds=config["thresholds"],
                  tags=manifest.get("tags", {}), version=version,
                  index_folder=index_folder, index_info=info)
