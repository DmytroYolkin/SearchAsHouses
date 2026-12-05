"""translate_nl_fr (#36): translate alert texts from English into Dutch and French.

An Azure ML parallel job: the validated alerts (an MLTable) are cut into mini-batches of about
the same size, and every worker process calls init() once (loads the two models) and then run()
for each mini-batch (a pandas DataFrame of alerts).

What is translated: the parts of an alert that a Dutch or French seller would write in their own
language, the product type ("Children's rain jacket") and the description. Brand, name and model
stay as they are (names and codes are not translated in a real listing either). build_pairs (#37)
puts them together into NL/FR listing-like texts.

Which alerts: a fixed share (`--share`), picked by a hash of the alert_id, so the same alerts are
picked in every run and in every mini-batch, without knowing the other mini-batches. Translation
on CPU is slow, so a share keeps the cost low: picked alerts get both languages.

Models: Helsinki-NLP opus-mt-en-nl and opus-mt-en-fr (MarianMT, Apache 2.0, about 75M parameters
each), pinned to a revision. Greedy decoding, descriptions cut to `--max-chars` on a word boundary.
Guard: a translation with far more words than its source is a known failure of these models on
very short inputs ("Kettlebell" -> "KettlebellCity in New Jersey USA"); then the English text is
kept for the product, and the description is dropped.

Output: one JSON line per input alert (the parallel job counts the returned lines to check that
every alert was handled): {"alert_id", "translations": {"nl": {"product", "description"},
"fr": {...}}}; "translations" is empty for alerts outside the share.
"""

import argparse
import hashlib
import json

MODELS = {  # language -> (HuggingFace model, pinned revision)
    "nl": ("Helsinki-NLP/opus-mt-en-nl", "8aad73b34ff36c090e7fc8a2eb7e2e7cca235d31"),
    "fr": ("Helsinki-NLP/opus-mt-en-fr", "dd7f6540a7a48a7f4db59e5c0b9c42c8eea67f18"),
}
LANGUAGES = tuple(MODELS)
FIELDS = ("product", "description")


def in_share(alert_id: str, share: float) -> bool:
    """True for a stable `share` of all alert ids (same answer in every run and process)."""
    bucket = int(hashlib.sha256(alert_id.encode("utf-8")).hexdigest()[:8], 16) / 2**32
    return bucket < share


def shorten(text: str | None, max_chars: int) -> str:
    """The text cut to at most max_chars characters, on a word boundary."""
    text = " ".join((text or "").split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:")


def plausible(source: str, target: str) -> bool:
    """False when the translation is empty or much longer than its source (a hallucination)."""
    words = len(source.split())
    return bool(target.strip()) and len(target.split()) <= 3 * words + 3


def translate_rows(rows: list[dict], translate, share: float, max_chars: int) -> list[dict]:
    """One output record per input row.

    translate(texts, language) -> translated texts (same order). Every distinct text is sent once
    per language (the same product type often appears many times in one mini-batch).
    """
    picked = [r for r in rows if r.get("alert_id") and in_share(str(r["alert_id"]), share)]
    sources = {id(r): {"product": " ".join((r.get("product") or "").split()),
                       "description": shorten(r.get("description"), max_chars)} for r in picked}
    unique = sorted({t for s in sources.values() for t in s.values() if t})

    done = {}
    for language in LANGUAGES:
        translated = translate(unique, language) if unique else []
        done[language] = dict(zip(unique, translated))

    records = []
    for row in rows:
        translations = {}
        if id(row) in sources:
            for language in LANGUAGES:
                fields = {}
                for field in FIELDS:
                    source = sources[id(row)][field]
                    target = done[language].get(source, "") if source else ""
                    if source and plausible(source, target):
                        fields[field] = target
                    elif field == "product" and source:
                        fields[field] = source  # product types are often English in listings
                    else:
                        fields[field] = None
                translations[language] = fields
        records.append({"alert_id": row.get("alert_id"), "translations": translations})
    return records


class MarianTranslator:
    """The two MarianMT models; translates in batches, shortest texts together (less padding)."""

    def __init__(self, threads: int, batch_size: int):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        torch.set_num_threads(threads)
        self.torch, self.batch_size, self.models = torch, batch_size, {}
        for language, (name, revision) in MODELS.items():
            tokenizer = MarianTokenizer.from_pretrained(name, revision=revision)
            model = MarianMTModel.from_pretrained(name, revision=revision).eval()
            self.models[language] = (tokenizer, model)

    def __call__(self, texts: list[str], language: str) -> list[str]:
        tokenizer, model = self.models[language]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        result = [""] * len(texts)
        with self.torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                ids = order[start:start + self.batch_size]
                batch = tokenizer([texts[i] for i in ids], return_tensors="pt", padding=True,
                                  truncation=True, max_length=256)
                generated = model.generate(**batch, num_beams=1, max_new_tokens=256)
                for i, text in zip(ids, tokenizer.batch_decode(generated,
                                                               skip_special_tokens=True)):
                    result[i] = text
        return result


ARGS = None
TRANSLATOR = None


def init():
    """Called once per worker process by the parallel job: read the settings, load the models."""
    global ARGS, TRANSLATOR
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--share", type=float, default=0.3)
    parser.add_argument("--max-chars", type=int, default=300)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    ARGS, _ = parser.parse_known_args()  # the parallel job adds its own arguments too
    TRANSLATOR = MarianTranslator(ARGS.threads, ARGS.batch_size)
    print("translate_nl_fr: models loaded,", vars(ARGS))


def run(mini_batch):
    """Called for each mini-batch (a pandas DataFrame of alerts): one JSON line per alert."""
    rows = mini_batch.to_dict("records")
    records = translate_rows(rows, TRANSLATOR, ARGS.share, ARGS.max_chars)
    picked = sum(bool(r["translations"]) for r in records)
    print(f"translate_nl_fr: {len(rows)} alerts, {picked} translated")
    return [json.dumps(r, ensure_ascii=False) for r in records]
