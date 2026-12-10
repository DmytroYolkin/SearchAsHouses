"""Data for the re-ranker (#69): queries, top-k candidate groups and recall. Standard library only.

A query is a listing-like text with the alert it was made from (build_pairs: train anchors, test
pairs with label 1). The matcher + FAISS index give its top k candidate alerts; the re-ranker
learns to put the right alert first among them. It never sees alerts outside the top k, so a
query whose alert is not in its top k cannot teach it anything and is left out of training
(it still counts as a miss in the recall numbers).
"""

import json
import random
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def train_queries(pairs: list[dict]) -> list[dict]:
    """One query per distinct (anchor, alert_id) of the build_pairs train triplets.

    The same anchor appears with several hard negatives; the re-ranker gets its negatives from
    the index instead, so the triplets are reduced to their anchors.
    """
    seen, queries = set(), []
    for pair in pairs:
        key = (pair["anchor"], pair["alert_id"])
        if key not in seen:
            seen.add(key)
            queries.append({"query": pair["anchor"], "alert_id": pair["alert_id"],
                            "view": pair.get("view", ""), "lang": pair.get("lang", "en")})
    return queries


def test_queries(pairs: list[dict]) -> list[dict]:
    """The test pairs that belong to an alert (label 1); normal listings have no right answer."""
    return [{"query": p["query"], "alert_id": p["alert_id"], "view": p.get("view", ""),
             "lang": p.get("lang", "en")} for p in pairs if p.get("label")]


def split_by_alert(queries: list[dict], val_share: float, seed: int):
    """Hold out every query of a random share of the alerts (no alert on both sides)."""
    alert_ids = sorted({q["alert_id"] for q in queries})
    random.Random(seed).shuffle(alert_ids)
    held_out = set(alert_ids[:round(len(alert_ids) * val_share)])
    train = [q for q in queries if q["alert_id"] not in held_out]
    val = [q for q in queries if q["alert_id"] in held_out]
    return train, val


def sample(queries: list[dict], max_queries: int, seed: int) -> list[dict]:
    """A seeded sample of at most max_queries (0 = all), to keep CPU training short."""
    if not max_queries or len(queries) <= max_queries:
        return list(queries)
    return random.Random(seed).sample(queries, max_queries)


def training_group(query: dict, candidates: list[tuple[str, float]], negatives: int):
    """The right alert + the `negatives` best-ranked wrong ones from the top k, or None.

    candidates: (alert_id, cosine) in matcher order. The hardest negatives (most similar to the
    query for the matcher) teach the most. Returns (candidates, index of the right alert = 0).
    """
    right = [c for c in candidates if c[0] == query["alert_id"]]
    if not right:
        return None  # the right alert is not in the top k: nothing to re-rank
    wrong = [c for c in candidates if c[0] != query["alert_id"]][:negatives]
    return right + wrong


def recall_at(ranked: list[list[str]], truth: list[str], k: int) -> float:
    """Share of queries whose right alert is in the first k of its ranked alert IDs."""
    if not truth:
        return 0.0
    return sum(t in r[:k] for r, t in zip(ranked, truth)) / len(truth)
