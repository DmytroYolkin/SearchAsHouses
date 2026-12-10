"""Unit tests for the re-ranker (#69): exact-match features, candidate groups, recall, model."""

import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "azureml" / "components" / "train_reranker" / "src"))
import reranker_data as rd  # noqa: E402
import reranker_features as rf  # noqa: E402

ALERT = {"alert_id": "SR/01234/26", "brand": "Nihao-Jewelry", "model": "NH4008-1518|M12",
         "barcodes": ["5412345678901"]}


def test_barcode_brand_and_model_are_found_in_a_listing():
    listing = "NIHAO JEWELRY ketting nh4008 1518, EAN 5412345678901"
    assert rf.pair_features(listing, ALERT) == {"barcode": 1, "brand": 1, "model": 1}
    assert rf.feature_vector(listing, ALERT) == [1.0, 1.0, 1.0]


def test_near_misses_do_not_count():
    # a longer number around the barcode, the brand as part of another word, a short model
    listing = "collier nihaojewelry 54123456789012 model M12"
    assert rf.pair_features(listing, ALERT) == {"barcode": 0, "brand": 0, "model": 0}


def test_missing_alert_fields_give_zeros():
    assert rf.pair_features("any listing 12345678", {"alert_id": "X"}) == {
        "barcode": 0, "brand": 0, "model": 0}
    assert rf.model_numbers("12|A3|AB-1234") == ["ab1234"]


def test_queries_from_triplets_and_test_pairs():
    triplets = [{"anchor": "kettle K1", "alert_id": "A", "view": "title", "lang": "en"},
                {"anchor": "kettle K1", "alert_id": "A", "view": "title", "lang": "en"},  # 2nd neg.
                {"anchor": "waterkoker K1", "alert_id": "A", "view": "title", "lang": "nl"}]
    assert [q["query"] for q in rd.train_queries(triplets)] == ["kettle K1", "waterkoker K1"]
    test = [{"query": "toy", "alert_id": "B", "label": 1},
            {"query": "sofa", "alert_id": "", "label": 0}]
    assert rd.test_queries(test) == [{"query": "toy", "alert_id": "B", "view": "", "lang": "en"}]


def test_validation_alerts_are_never_in_training():
    queries = [{"query": f"q{i}", "alert_id": f"A{i % 20}"} for i in range(100)]
    train, val = rd.split_by_alert(queries, 0.25, seed=42)
    assert {q["alert_id"] for q in train}.isdisjoint({q["alert_id"] for q in val})
    assert len({q["alert_id"] for q in val}) == 5 and len(train) + len(val) == 100
    assert len(rd.sample(queries, 10, seed=1)) == 10 and rd.sample(queries, 0, seed=1) == queries


def test_training_group_puts_the_right_alert_first_with_the_hardest_negatives():
    found = [("X", 0.9), ("A", 0.8), ("Y", 0.7), ("Z", 0.6)]
    assert rd.training_group({"alert_id": "A"}, found, negatives=2) == [
        ("A", 0.8), ("X", 0.9), ("Y", 0.7)]
    assert rd.training_group({"alert_id": "Q"}, found, negatives=2) is None  # not in the top k


def test_recall_at():
    ranked = [["A", "B"], ["C", "A"], ["B", "C"]]
    assert rd.recall_at(ranked, ["A", "A", "A"], k=1) == 1 / 3
    assert rd.recall_at(ranked, ["A", "A", "A"], k=2) == 2 / 3
    assert rd.recall_at([], [], k=1) == 0.0


def tiny_reranker():
    """A 3-layer random XLM-R cross-encoder with a fake tokenizer (no download)."""
    torch = pytest.importorskip("torch")  # needs torch + transformers: runs locally, skipped in CI
    transformers = pytest.importorskip("transformers")
    import reranker_model as rm

    config = transformers.XLMRobertaConfig(vocab_size=64, hidden_size=8, num_hidden_layers=3,
                                           num_attention_heads=2, intermediate_size=16,
                                           max_position_embeddings=80, num_labels=1)
    cross_encoder = transformers.XLMRobertaForSequenceClassification(config).eval()

    def tokenizer(queries, texts, **_):
        ids = [[2 + ord(c) % 60 for c in (q + " " + t)[:40]] for q, t in zip(queries, texts)]
        width = max(len(row) for row in ids)
        padded = [row + [1] * (width - len(row)) for row in ids]  # 1 = XLM-R padding id
        return {"input_ids": torch.tensor(padded),
                "attention_mask": torch.tensor([[int(t != 1) for t in row] for row in padded])}

    return rm, rm.Reranker(cross_encoder, tokenizer, max_length=40)


def test_reranker_starts_as_cross_encoder_only_and_freezes_lower_layers():
    rm, model = tiny_reranker()
    assert rm.weights(model) == {"cross_encoder": 1.0, "barcode": 0.0, "brand": 0.0,
                                 "model": 0.0, "cosine": 0.0, "bias": 0.0}
    rm.freeze_lower_layers(model, unfreeze_layers=1)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(".layer.2." in n or n.startswith(("cross_encoder.classifier", "combine"))
               for n in trainable)
    assert any(".layer.2." in n for n in trainable) and "combine.weight" in trainable


def test_a_model_number_match_raises_the_score():
    rm, model = tiny_reranker()
    import torch

    with torch.no_grad():
        model.combine.weight[0, rm.INPUTS.index("model")] = 5.0
    other = {"alert_id": "B", "brand": "Other", "model": "ZZ9999"}
    scores = rm.score(model, "Nihao ring NH4008-1518", [ALERT, other], ["Ring.", "Ring."],
                      [0.5, 0.5])
    assert len(scores) == 2 and scores[0] == pytest.approx(scores[1] + 5.0, abs=1e-4)
