"""Baselines for evaluate (#26): what the trained models must beat.

- bm25_rank: word search over the alert texts (Okapi BM25), for matching.
- code_match: exact barcode, otherwise brand + model number, for matching.
- tfidf_lr: TF-IDF + logistic regression (one-vs-rest), for the risk types.

bm25_rank and code_match use the standard library only; tfidf_lr needs scikit-learn (part of the
train-cpu image through sentence-transformers, and of requirements-dev.txt for CI).
"""

import heapq
import math
import re
from collections import Counter, defaultdict

BM25_K1 = 1.5  # how fast the score of a repeated word saturates
BM25_B = 0.75  # how much long alert texts are penalized
BARCODE = re.compile(r"(?<!\d)(?:\d{8}|\d{12,14})(?!\d)")  # EAN-8, UPC-A, EAN-13, GTIN-14
MIN_MODEL_CHARS = 4  # shorter model numbers ("12", "A3") match too much by chance


def words(text: str) -> list[str]:
    """Lowercase words (letters and digits, accents kept)."""
    return re.findall(r"\w+", (text or "").lower())


def bm25_rank(queries: list[str], documents: list[dict], k: int = 10) -> list[list[tuple]]:
    """Top k (alert_id, score) per query, best first. documents: {"alert_id", "text"}.

    score(query, doc) = sum over the query words w in doc of
        idf(w) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * doc_length / average_length))
    with idf(w) = ln((N - df + 0.5) / (df + 0.5) + 1): rare words count much more.
    """
    postings = defaultdict(list)  # word -> [(document index, count in that document)]
    lengths = []
    for i, doc in enumerate(documents):
        counts = Counter(words(doc["text"]))
        lengths.append(sum(counts.values()))
        for word, tf in counts.items():
            postings[word].append((i, tf))
    n, average = len(documents), sum(lengths) / max(len(lengths), 1)
    norm = [BM25_K1 * (1 - BM25_B + BM25_B * length / average) for length in lengths]
    idf = {w: math.log((n - len(p) + 0.5) / (len(p) + 0.5) + 1) for w, p in postings.items()}

    results = []
    for query in queries:
        scores = defaultdict(float)
        for word in set(words(query)):
            for i, tf in postings.get(word, ()):
                scores[i] += idf[word] * tf * (BM25_K1 + 1) / (tf + norm[i])
        best = heapq.nlargest(k, scores.items(), key=lambda item: (item[1], -item[0]))
        results.append([(documents[i]["alert_id"], score) for i, score in best])
    return results


def phrase(text: str) -> str:
    """'Nihao-Jewelry ' -> 'nihao jewelry' (words joined by one space)."""
    return " ".join(words(text))


def compact(text: str) -> str:
    """'B85-859 234' -> 'b85859234' (letters and digits only), to compare model numbers."""
    return "".join(words(text))


def model_numbers(model: str | None) -> list[str]:
    """The model field can hold several numbers ('NH40081518|M1270'); keep the useful ones."""
    parts = [compact(part) for part in re.split(r"[|,;]", model or "")]
    return [p for p in parts if len(p) >= MIN_MODEL_CHARS and any(c.isdigit() for c in p)]


def code_match(queries: list[str], alerts: list[dict]) -> list[list[str]]:
    """Alert ids per query: barcode matches first, then brand + model number matches.

    alerts: validated alerts with alert_id, barcodes, brand, model. A barcode is an 8, 12, 13
    or 14 digit number in the query that is also an alert's barcode. Otherwise an alert matches
    when its brand appears as words in the query and one of its model numbers appears too.
    """
    by_barcode = defaultdict(list)
    by_brand = defaultdict(list)  # brand phrase -> [(alert_id, model numbers)]
    for alert in alerts:
        for code in alert.get("barcodes") or []:
            by_barcode[code].append(alert["alert_id"])
        brand, models = phrase(alert.get("brand") or ""), model_numbers(alert.get("model"))
        if brand and models:
            by_brand[brand].append((alert["alert_id"], models))
    longest = max((len(b.split()) for b in by_brand), default=0)

    results = []
    for query in queries:
        found = [a for code in BARCODE.findall(query) for a in by_barcode.get(code, [])]
        tokens, packed = words(query), compact(query)
        for size in range(1, longest + 1):  # every run of 1..longest words could be a brand
            for start in range(len(tokens) - size + 1):
                for alert_id, models in by_brand.get(" ".join(tokens[start:start + size]), []):
                    if any(m in packed for m in models):
                        found.append(alert_id)
        results.append(list(dict.fromkeys(found)))  # drop repeats, keep the order
    return results


def tfidf_lr(train_texts: list[str], train_targets: list[list[int]], texts: list[str]):
    """Probability per label (one column per label) for `texts`, from TF-IDF + LR.

    TF-IDF of words and word pairs (seen in >= 2 texts, sublinear counts), then one logistic
    regression per label with balanced class weights, so rare risk types are not ignored.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    features = vectorizer.fit_transform(train_texts)
    model = OneVsRestClassifier(LogisticRegression(max_iter=2000, class_weight="balanced"))
    model.fit(features, train_targets)
    return model.predict_proba(vectorizer.transform(texts)).tolist()
