"""Unit tests for the baselines of evaluate (#26): one test per baseline, on hand-made alerts."""

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "azureml" / "components" / "evaluate" / "src"))
import baselines as bl  # noqa: E402

ALERTS = [
    {"alert_id": "A1", "brand": "Flying Tiger", "model": "3033045", "barcodes": ["5713231234567"],
     "text": "Musical toy. Xylophone. Flying Tiger 3033045. Wooden xylophone with metal strips."},
    {"alert_id": "A2", "brand": "Nihao Jewelry", "model": "NH40081518|M1270", "barcodes": [],
     "text": "Ring. Nihao Jewelry NH40081518. Set of four adjustable rings with butterflies."},
    {"alert_id": "A3", "brand": None, "model": "12", "barcodes": ["12345678"],
     "text": "Charger. USB charger with a plug that can overheat."},
]


def test_bm25_ranks_the_alert_with_the_rarest_shared_words_first():
    results = bl.bm25_rank(["wooden xylophone for kids", "adjustable butterfly ring",
                            "garden hose"], ALERTS, k=2)
    assert [alert_id for alert_id, _ in results[0]] == ["A1"]
    assert results[1][0][0] == "A2"
    assert results[2] == []  # no shared word: no candidates at all
    # A word in every text ("with") counts much less than a rare one ("xylophone").
    with_only = bl.bm25_rank(["with"], ALERTS)[0][0][1]
    assert with_only < bl.bm25_rank(["xylophone"], ALERTS)[0][0][1]


def test_code_match_by_barcode_then_by_brand_and_model():
    queries = [
        "Houten xylofoon EAN 5713231234567",  # barcode only
        "Flying-Tiger houten xylofoon 3033-045",  # brand + model, written differently
        "Bague papillon NIHAO JEWELRY m1270",  # second model number of A2
        "Flying Tiger xylophone, other model 999999",  # brand without its model: no match
        "Adapter 12345678 and 12 volt",  # 8-digit barcode of A3; model "12" is too short
    ]
    assert bl.code_match(queries, ALERTS) == [["A1"], ["A1"], ["A2"], [], ["A3"]]
    assert bl.model_numbers("NH40081518| M1270 ;12") == ["nh40081518", "m1270"]


def test_tfidf_lr_learns_risk_types_from_words():
    train = ["toy with small parts", "small parts doll", "plastic toy small parts",
             "charger overheats", "plug overheats fire", "charger cable overheats"]
    targets = [[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]]  # [Choking, Fire]
    probs = bl.tfidf_lr(train, targets, ["small parts toy", "charger overheats"])
    assert probs[0][0] > 0.5 > probs[0][1]
    assert probs[1][1] > 0.5 > probs[1][0]
