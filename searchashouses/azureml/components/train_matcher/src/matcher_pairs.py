"""Pair loader and batching for the matcher (#21). Standard library only, so CI tests it.

A training pair (triplet) from build_pairs:
    anchor   = a listing-like view of an alert (seller title or description)
    positive = the alert text (what the FAISS index will hold)
    negative = a similar ABO listing of another brand (a "hard negative")
"""

import json
import random
from pathlib import Path

FIELDS = ("anchor", "positive", "negative", "alert_id")


def load_pairs(folder, max_pairs: int = 0, seed: int = 42) -> list[dict]:
    """Read train/pairs.jsonl; skip rows with an empty field; optional random sample."""
    pairs = []
    with (Path(folder) / "pairs.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if all(row.get(field) for field in FIELDS):
                pairs.append({field: row[field] for field in FIELDS})
    if max_pairs and max_pairs < len(pairs):
        pairs = random.Random(seed).sample(pairs, max_pairs)
    return pairs


def split_by_alert(pairs: list[dict], share: float, seed: int) -> tuple[list, list]:
    """(train, validation): all views of one alert go to the same side."""
    alerts = sorted({p["alert_id"] for p in pairs})
    random.Random(seed).shuffle(alerts)
    val_alerts = set(alerts[:round(len(alerts) * share)])
    return ([p for p in pairs if p["alert_id"] not in val_alerts],
            [p for p in pairs if p["alert_id"] in val_alerts])


def batches_without_duplicates(pairs: list[dict], size: int, seed: int) -> list[list[dict]]:
    """Shuffled batches in which no alert and no text appears twice.

    The loss treats every other alert text in a batch as a wrong answer. If the same alert (or
    the same text) were in the batch twice, the model would be punished for a right answer.
    A pair that would repeat something waits for a later batch.
    """
    waiting = list(pairs)
    random.Random(seed).shuffle(waiting)
    batches = []
    while waiting:
        batch, seen, later = [], set(), []
        for i, pair in enumerate(waiting):
            if len(batch) == size:
                later.extend(waiting[i:])  # batch full: the rest waits, without checking
                break
            keys = {pair["alert_id"], pair["anchor"], pair["positive"], pair["negative"]}
            if keys & seen:
                later.append(pair)  # would repeat something: try again in the next batch
            else:
                batch.append(pair)
                seen |= keys
        batches.append(batch)
        waiting = later
    return batches


def recall_at_k(ranked: list[list[str]], truth: list[str], k: int = 10) -> float:
    """Share of queries whose right alert is in their top k."""
    return sum(t in r[:k] for r, t in zip(ranked, truth)) / max(len(truth), 1)
