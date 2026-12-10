# Hand-written test listings

Test listings written as a BelBazaar seller would write them, to test the matcher on natural Dutch (and French, #35) text instead of machine translations (#34). Each listing is based on one real Safety Gate alert, which is the right answer.

- `nl.jsonl`: 25 Dutch listings (`HW-NL-01` to `HW-NL-25`).
- One JSON line per listing in the /screen format, plus the alert it was written from: `listing_id`, `language`, `brand` (null when the seller gives none), `title`, `description`, `alert_id`.

How the alerts were chosen:
- Only test-split alerts of `safetygate_alerts` version 1 (published in the last 30 days before the pull). The matcher never trained on them.
- Spread over categories and risk types: toys, electrical appliances, cosmetics, clothing, childcare articles, protective equipment, an e-bike, a lighter and a speaker. Risk types include choking, strangulation, chemical, electric shock, fire, burns, suffocation, entrapment, injuries, damage to sight and damage to hearing.
- Left out: motor vehicles (not sold on BelBazaar), the alerts already used in `listings_belbazaar.json`, and groups of near-identical alerts (perfumes of one maker, unbranded USB chargers).

How the listings were written:
- In the seller's own words. The alert description is not copied or translated sentence by sentence.
- No hazard information: sellers do not describe their product as dangerous.
- Brand, product name and model number appear as a seller would give them. About half of the listings carry a model or article number or an EAN; the rest have none.

Check: `tests/ingest/test_handwritten.py`, which also validates every listing against the gateway's request model.

Brand names belong to their rightholders. The alert data comes from Safety Gate (see the attribution in the main README).
