"""Metrics, verdict threshold and deploy flag for evaluate (#27). Standard library only.

A scored query (one row) looks like:
    {"alert_id": "SR/03255/26" or None,   # the right alert; None for a normal listing
     "group": "en-title",                 # language/source, e.g. en-title, nl, handwritten-fr
     "results": [("SR/03255/26", 0.91), ("SR/01111/25", 0.64), ...]}   # best first, top 10

The targets (CLAUDE.md): recall@10 >= 0.80 (translated) and >= 0.60 (hand-written); precision at
the verdict threshold >= 0.70; <= 20 false flags per 1,000 normal listings; language gap <= 10
points; hazard macro-F1 >= TF-IDF + LR + 5.
"""

import math
import random

TARGET_RECALL = 0.80  # the verdict threshold must still catch this share of the test matches


def right_score(row: dict, k: int = 10):
    """Score of the right alert in the top k of a positive row, or None when it is not there."""
    for alert_id, score in row["results"][:k]:
        if alert_id == row["alert_id"]:
            return score
    return None


def recall_at_k(rows: list[dict], k: int = 10) -> float | None:
    """Share of positive rows whose right alert is in the top k (None: no positive rows)."""
    positives = [r for r in rows if r["alert_id"]]
    if not positives:
        return None
    return sum(right_score(r, k) is not None for r in positives) / len(positives)


def recall_by_group(rows: list[dict], k: int = 10) -> dict:
    """recall@k per group (language/source), only for groups with positive rows."""
    groups = sorted({r["group"] for r in rows if r["alert_id"]})
    return {g: recall_at_k([r for r in rows if r["group"] == g], k) for g in groups}


def verdict_threshold(rows: list[dict], target: float = TARGET_RECALL, k: int = 10):
    """The highest score that still catches `target` of the test matches: (threshold, caught).

    A match is caught when its right alert is in the top k with a score >= the threshold.
    A higher threshold means fewer flags, so we take the highest one that reaches the target.
    If even the lowest threshold cannot reach it, take the lowest right-alert score (catch
    everything the matcher can) and report the share that is caught.
    """
    positives = [r for r in rows if r["alert_id"]]
    hits = sorted((s for s in (right_score(r, k) for r in positives) if s is not None),
                  reverse=True)
    if not hits:
        return None, 0.0
    needed = math.ceil(target * len(positives))  # how many matches must be caught
    threshold = hits[min(needed, len(hits)) - 1]
    caught = sum(s >= threshold for s in hits) / len(positives)
    return threshold, caught


def is_flagged(row: dict, threshold: float) -> bool:
    """A listing is flagged when its best alert scores at least the threshold."""
    return bool(row["results"]) and row["results"][0][1] >= threshold


def flag_rate_by_group(rows: list[dict], threshold: float) -> dict:
    """Share of the rows of each group that is flagged at the threshold (#72)."""
    groups = sorted({r["group"] for r in rows})
    return {g: sum(is_flagged(r, threshold) for r in rows if r["group"] == g)
            / sum(1 for r in rows if r["group"] == g) for g in groups}


def precision_at(rows: list[dict], threshold: float, k: int = 10) -> float | None:
    """Share of flagged listings whose right alert is shown (in the top k, score >= threshold)."""
    flagged = [r for r in rows if is_flagged(r, threshold)]
    if not flagged:
        return None
    correct = sum(1 for r in flagged if r["alert_id"]
                  and (right_score(r, k) or -math.inf) >= threshold)
    return correct / len(flagged)


def false_flags_per_1000(rows: list[dict], threshold: float) -> float | None:
    """Flagged normal listings per 1,000 normal listings."""
    normals = [r for r in rows if not r["alert_id"]]
    if not normals:
        return None
    return 1000 * sum(is_flagged(r, threshold) for r in normals) / len(normals)


def language_gap(recalls: dict) -> float | None:
    """Largest minus smallest recall over the languages, in points (None: < 2 languages)."""
    values = [v for v in recalls.values() if v is not None]
    return 100 * (max(values) - min(values)) if len(values) >= 2 else None


def macro_f1(probs: list[list[float]], targets: list[list[int]], thresholds: list[float]):
    """Mean F1 over the labels (rare risk types count as much as common ones)."""
    scores = []
    for j, threshold in enumerate(thresholds):
        tp = fp = fn = 0
        for p, t in zip(probs, targets):
            predicted, actual = p[j] >= threshold, t[j] == 1
            if predicted and actual:
                tp += 1  # true positive
            elif predicted:
                fp += 1  # false positive
            elif actual:
                fn += 1  # missed
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)


def tune_thresholds(probs: list[list[float]], targets: list[list[int]]) -> list[float]:
    """Per label, the threshold on 0.05 ... 0.95 with the best F1 on validation rows.

    The same rule as train_hazard (#24), so a baseline gets the same treatment as the model:
    a tie goes to the threshold nearest 0.5, and with fewer than 5 positives 0.5 is kept.
    """
    grid = [round(0.05 * i, 2) for i in range(1, 20)]
    thresholds = []
    for j in range(len(targets[0])):
        column = [[p[j]] for p in probs]
        truth = [[t[j]] for t in targets]
        if sum(t[0] for t in truth) < 5:
            thresholds.append(0.5)
            continue
        thresholds.append(max(grid, key=lambda th: (macro_f1(column, truth, [th]),
                                                    -abs(th - 0.5))))
    return thresholds


def bootstrap_gap(score_a, score_b, n_rows: int, rounds: int = 1000, seed: int = 0) -> dict:
    """95% interval of score_a(rows) - score_b(rows) over resampled rows.

    score_a and score_b take a list of row indices (drawn with replacement) and return a score.
    Shows whether a difference is real or could be luck on a small test set (#113).
    """
    rng = random.Random(seed)
    gaps = []
    for _ in range(rounds):
        sample = [rng.randrange(n_rows) for _ in range(n_rows)]
        gaps.append(score_a(sample) - score_b(sample))
    gaps.sort()
    return {"low": gaps[int(0.025 * rounds)], "median": gaps[rounds // 2],
            "high": gaps[int(0.975 * rounds) - 1]}


def deploy_flag(candidate: dict, production: dict | None) -> bool:
    """True when there is no production bundle yet, or when the candidate finds more matches
    (higher recall@10) without losing precision. Metric dicts: recall_at_10, precision."""
    if not production:
        return True
    better_recall = candidate["recall_at_10"] > production["recall_at_10"]
    same_precision = (candidate.get("precision") or 0) >= (production.get("precision") or 0)
    return better_recall and same_precision
