# Hand-written test listings

Test listings written as a BelBazaar seller would write them, to test the matcher on natural Dutch (#34) and French (#35) text instead of machine translations. Each listing is based on one real Safety Gate alert, which is the right answer.

- `nl.jsonl`: 25 Dutch listings (`HW-NL-01` to `HW-NL-25`).
- `fr.jsonl`: 25 French listings (`HW-FR-01` to `HW-FR-25`), each from a different alert than the Dutch ones.
- One JSON line per listing in the /screen format, plus the alert it was written from: `listing_id`, `language`, `brand` (null when the seller gives none), `title`, `description`, `alert_id`.

How the alerts were chosen:
- Only test-split alerts of `safetygate_alerts` version 1 (published in the last 30 days before the pull). The matcher never trained on them.
- Spread over categories and risk types. Dutch: toys, electrical appliances, cosmetics, clothing, childcare articles, protective equipment, an e-bike, a lighter and a speaker. French: toys, electrical appliances (hair straightener, welder, charger, compressor), cosmetics and soap, clothing, childcare articles (swim seat, travel cot), a buoyancy aid, FFP2 masks, walking poles and a PVC tablecloth. Risk types include choking, strangulation, chemical, electric shock, fire, burns, suffocation, entrapment, injuries, damage to sight and damage to hearing.
- Left out: motor vehicles (not sold on BelBazaar), the alerts already used in `listings_belbazaar.json`, and groups of near-identical alerts (perfumes of one maker, unbranded USB chargers).

How the listings were written:
- In the seller's own words. The alert description is not copied or translated sentence by sentence.
- No hazard information: sellers do not describe their product as dangerous.
- Brand, product name and model number appear as a seller would give them. About half of the listings carry a model or article number or an EAN; the rest have none.

Check: `tests/ingest/test_handwritten.py`, which also validates every listing against the gateway's request model and refuses origin phrases ("made in", "fabriqué en"; the gateway strips them anyway).

Data asset (#35): `python ingest/register.py handwritten_test` copies `nl.jsonl`, `fr.jsonl` and this README (LF line endings) to `data/raw/handwritten/<date>-<hash>/` and registers them as `handwritten_test` (datastore `listings`, folder `handwritten/<date>-<hash>/`); skipped when the content hash equals the newest version's. `train_pipeline.yml` passes the pinned version to evaluate, which logs `handwritten_*` metrics (recall@1/@10 per language, BM25 recall@10, the share flagged at the verdict threshold).

Brand names belong to their rightholders. The alert data comes from Safety Gate (see the attribution in the main README).
