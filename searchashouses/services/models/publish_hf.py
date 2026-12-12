"""Publish the matcher of a bundle on the HuggingFace Hub with a model card (#75).

The matcher is a SentenceTransformer folder (train_matcher's model.save), so after the upload
`SentenceTransformer("<user>/searchashouses-matcher")` loads it. The model card (README.md) is
written from the bundle's own files: bundle.json (version, git commit, data versions),
matcher_config.json (base model, settings) and metrics.json (evaluate's test metrics).

The token comes from HF_TOKEN in the git-ignored .env (a HuggingFace token with write access),
never from the command line or git. Run from searchashouses/ after fetch_bundle.py:
  python services/models/publish_hf.py --bundle services/models/bundle --dry-run   # card only
  python services/models/publish_hf.py --bundle services/models/bundle             # upload
"""

import argparse
import json
import os
import shutil
from pathlib import Path

REPO_NAME = "searchashouses-matcher"
GITHUB = "https://github.com/DmytroYolkin/SearchAsHouses"
SAFETY_GATE_CREDIT = (
    "Contains product safety alert data from Safety Gate, the EU rapid alert system for "
    "dangerous non-food products (European Commission, https://ec.europa.eu/safety-gate-alerts/),"
    " © European Union, 1995-2026. The weekly report data is published under CC0 1.0 "
    "(data.europa.eu dataset rapex-rapid-alert-system-non-food); this project parsed, cleaned "
    "and translated it. Product photos and brand names belong to their rightholders. "
    "SearchAsHouses is not affiliated with or endorsed by the European Commission.")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def pct(metrics: dict, key: str) -> str:
    value = metrics.get(key)
    return "n/a" if value is None else f"{100 * value:.1f}%"


def model_card(bundle: dict, config: dict, metrics: dict) -> str:
    """The README.md of the Hub repo: metadata header + plain-English card."""
    tags = bundle.get("tags", {})
    version = tags.get("bundle_version") or bundle.get("version", "?")
    rows = [("All test views (EN/NL/FR)", "matcher_recall_at_10", "bm25_recall_at_10")]
    languages = (("en", "English"), ("nl", "Dutch"), ("fr", "French"))
    rows += [(f"{name} views", f"matcher_recall_at_10_lang_{lang}",
              f"bm25_recall_at_10_lang_{lang}") for lang, name in languages]
    table = "\n".join(f"| {label} | {pct(metrics, a)} | {pct(metrics, b)} |"
                      for label, a, b in rows)
    threshold = metrics.get("matcher_verdict_threshold")
    gap = metrics.get("matcher_language_gap")
    base = config.get("base_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return f"""---
language: [en, nl, fr]
license: apache-2.0
library_name: sentence-transformers
pipeline_tag: sentence-similarity
base_model: {base}
tags: [sentence-transformers, product-safety, safety-gate, multilingual, retrieval]
---

# SearchAsHouses matcher

A multilingual sentence encoder that puts a product listing (Dutch, French or English) close to
the EU Safety Gate alert about the same product. It is the matcher of
[SearchAsHouses]({GITHUB}), a student MLOps project (Howest MCT): listings of a fictional Belgian
marketplace are compared with Safety Gate alerts, and possible matches go to a human compliance
officer.

## Intended use and limits
- **For human review only.** A high similarity means "this listing looks like the product of
  that alert", never "this product is dangerous". The model gives no legal conclusion and must not
  be used to remove listings automatically.
- Trained on alert texts and generated listing views; real seller texts score lower (on 50
  hand-written Dutch/French listings the right alert was in the top 10 for all, but only 76% reached
  the verdict threshold).
- Dutch and French training views are machine translations of the English alerts.
- Products without a brand, model or distinctive wording are hard to tell apart.

## Usage
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("<user>/{REPO_NAME}")
vectors = model.encode(["Houten xylofoon voor kinderen", "Wooden xylophone. Toy for children"],
                       normalize_embeddings=True)
print(vectors[0] @ vectors[1])  # cosine similarity
```
In SearchAsHouses the alert vectors sit in a FAISS inner-product index; a listing is a possible
match when its best cosine is at least {"n/a" if threshold is None else round(threshold, 3)}
(the verdict threshold chosen on the test set).

## Training
- Base: `{base}` (revision `{config.get("base_revision", "?")[:7]}`, Apache 2.0).
- Data: about 12,000 Safety Gate alerts (2023-12 to 2026-11). Anchor = a listing-like view of an
  alert (seller title or description; Dutch/French views from Helsinki-NLP opus-mt translations),
  positive = the alert text, hard negative = an Amazon Berkeley Objects listing that shares rare
  words but not the brand.
- Loss: MultipleNegativesRankingLoss, batch 32, top {config.get("unfreeze_layers", 4)} of 12
  layers trainable, 1 epoch, {config.get("max_length", 128)} tokens, mean pooling, cosine.
- Bundle version {version}, git commit `{tags.get("git_commit", "?")[:7]}`; data versions:
  safetygate_alerts {tags.get("safetygate_alerts_version", "?")}, \
abo_listings {tags.get("abo_listings_version", "?")}.

## Evaluation
Test = alerts of the last 30 days (never seen in training), as English, Dutch and French listing
views, plus 2,000 normal listings. recall@10 = the right alert is among the 10 nearest alerts.

| Test queries | matcher recall@10 | BM25 recall@10 |
|---|---|---|
{table}

- Precision at the verdict threshold: {pct(metrics, "matcher_precision")}
- False flags per 1,000 normal listings: {metrics.get("matcher_false_flags_per_1000", "n/a")}
- Language gap (best - worst language recall@10): {"n/a" if gap is None else f"{gap:.1f}"} points

## Data and licences
- {SAFETY_GATE_CREDIT}
- Amazon Berkeley Objects (ABO) listings, CC BY 4.0: Collins et al., "ABO: Dataset and Benchmarks
  for Real-World 3D Object Understanding", CVPR 2022 (https://amazon-berkeley-objects.s3.amazonaws.com/index.html).
- Base model and translation models: Apache 2.0.

Code, pipeline and full metrics: {GITHUB}
"""


def build_folder(bundle_dir: Path, out: Path) -> Path:
    """Copy the matcher and write README.md (the card) into out."""
    matcher = bundle_dir / "matcher"
    if not (matcher / "modules.json").exists():
        raise SystemExit(f"{matcher} is not a SentenceTransformer folder (no modules.json)")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(matcher, out)
    bundle = read_json(bundle_dir / "bundle.json")
    version = (bundle_dir / "BUNDLE_VERSION.txt")
    if version.exists():
        bundle.setdefault("tags", {})["bundle_version"] = version.read_text().strip()
    card = model_card(bundle, read_json(matcher / "matcher_config.json"),
                      read_json(bundle_dir / "metrics.json"))
    (out / "README.md").write_text(card, encoding="utf-8")
    return out


def upload(folder: Path, private: bool) -> str:
    from dotenv import find_dotenv, load_dotenv
    from huggingface_hub import HfApi

    load_dotenv(find_dotenv(usecwd=True))
    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN missing in .env (a HuggingFace token with write access)")
    api = HfApi(token=token)
    repo_id = f"{api.whoami()['name']}/{REPO_NAME}"
    card = folder / "README.md"
    card.write_text(card.read_text(encoding="utf-8").replace("<user>/", repo_id.split("/")[0] +
                                                             "/"), encoding="utf-8")
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=str(folder), repo_type="model",
                      commit_message="SearchAsHouses matcher with model card (#75)")
    return repo_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path, default=Path("services/models/bundle"),
                        help="bundle folder from fetch_bundle.py")
    parser.add_argument("--out", type=Path, default=Path("services/models/hf_matcher"),
                        help="folder that is uploaded (git-ignored)")
    parser.add_argument("--dry-run", action="store_true", help="write the folder, do not upload")
    parser.add_argument("--private", action="store_true", help="create the Hub repo as private")
    args = parser.parse_args()
    folder = build_folder(args.bundle, args.out)
    print(f"model folder with card: {folder}")
    if not args.dry_run:
        repo_id = upload(folder, args.private)
        print(f"published https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
