"""Unit tests for translate_nl_fr (#36): batching logic with a fake translator (no models)."""

import json
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "azureml" / "components" / "translate_nl_fr" / "src"))
import translate_nl_fr as tr  # noqa: E402


class FakeTranslator:
    """Prefixes the language; remembers every call to check the batching."""

    def __init__(self, broken: dict | None = None):
        self.calls, self.broken = [], broken or {}

    def __call__(self, texts, language):
        self.calls.append((language, list(texts)))
        return [self.broken.get(t, f"[{language}] {t}") for t in texts]


def alerts(n):
    return [{"alert_id": f"SR/{i:05d}/26", "product": "Toy" if i % 2 else "USB charger",
             "description": f"Product number {i} for children.", "brand": "Brandname"}
            for i in range(n)]


def test_the_share_is_stable_and_about_right():
    ids = [f"SR/{i:05d}/26" for i in range(5000)]
    picked = [i for i in ids if tr.in_share(i, 0.3)]
    assert 0.27 < len(picked) / len(ids) < 0.33
    assert picked == [i for i in ids if tr.in_share(i, 0.3)]  # same alerts every time
    assert all(tr.in_share(i, 1.0) for i in ids) and not any(tr.in_share(i, 0.0) for i in ids)


def test_one_record_per_alert_and_each_distinct_text_translated_once_per_language():
    rows = alerts(40)
    fake = FakeTranslator()
    records = tr.translate_rows(rows, fake, share=1.0, max_chars=300)
    assert [r["alert_id"] for r in records] == [r["alert_id"] for r in rows]
    assert [c[0] for c in fake.calls] == ["nl", "fr"]  # one call per language per mini-batch
    sent = fake.calls[0][1]
    assert len(sent) == len(set(sent)) == 2 + 40  # 2 product types + 40 descriptions
    first = records[0]["translations"]
    assert first["nl"] == {"product": "[nl] USB charger",
                           "description": "[nl] Product number 0 for children."}
    assert first["fr"]["product"] == "[fr] USB charger"
    assert all("Brandname" not in t for t in sent)  # brands are not translated


def test_alerts_outside_the_share_get_an_empty_record():
    rows = alerts(200)
    fake = FakeTranslator()
    records = tr.translate_rows(rows, fake, share=0.3, max_chars=300)
    assert len(records) == 200  # the parallel job counts returned lines per mini-batch
    translated = [r for r in records if r["translations"]]
    assert 0 < len(translated) < 200
    assert all(r["translations"] == {} for r in records if not tr.in_share(r["alert_id"], 0.3))
    assert tr.translate_rows(rows, fake, share=0.0, max_chars=300)[0]["translations"] == {}


def test_long_descriptions_are_cut_on_a_word_boundary():
    text = "word " * 100
    assert tr.shorten(text, 22) == "word word word word"
    assert tr.shorten("short text", 300) == "short text"
    assert tr.shorten(None, 10) == ""


def test_a_hallucinated_translation_is_not_used():
    rows = [{"alert_id": "SR/00001/26", "product": "Kettlebell",
             "description": "Iron weight."}]
    fake = FakeTranslator(broken={"Kettlebell": "KettlebellCity in New Jersey USA and more words",
                                  "Iron weight.": ""})
    record = tr.translate_rows(rows, fake, share=1.0, max_chars=300)[0]["translations"]["nl"]
    assert record["product"] == "Kettlebell"  # the English product type is kept
    assert record["description"] is None  # an empty or wrong description is dropped


def test_run_returns_one_json_line_per_row():
    pandas = pytest.importorskip("pandas")
    tr.ARGS = type("Args", (), {"share": 1.0, "max_chars": 300})()
    tr.TRANSLATOR = FakeTranslator()
    lines = tr.run(pandas.DataFrame(alerts(5)))
    assert len(lines) == 5
    assert json.loads(lines[2])["translations"]["fr"]["product"] == "[fr] USB charger"
