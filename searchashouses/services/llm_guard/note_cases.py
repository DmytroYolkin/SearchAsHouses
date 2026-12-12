"""Build the cases for note_check.py (#183) from running models services.

A case is what llm-guard's /review gets for one listing: the listing text, the hazards and the
top 3 alerts with the fields the LLM may see. Each sample listing (data/samples/listings_belbazaar
.json + listing_nl.json) is sent to every given models service, because a different index (for
example staging's bundle index and production's refreshed index) gives a different top 3, and
the LLM's wording depends on it. `possible_match` says whether the gateway would ask for a note
at all (top score >= the bundle's verdict threshold).

Run from searchashouses/ with the models services port-forwarded, for example
  kubectl -n searchashouses-staging port-forward svc/models 18001:8001
  kubectl -n searchashouses port-forward svc/models 18002:8001
  python services/llm_guard/note_cases.py data/samples/note_cases.jsonl \
      staging=http://127.0.0.1:18001 production=http://127.0.0.1:18002
"""

import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gateway"))
from gateway.main import ListingIn, listing_text  # noqa: E402
from llm_guard.main import ALERT_FIELDS, MAX_CITED  # noqa: E402

SAMPLES = HERE.parents[1] / "data" / "samples"


def call(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def sample_listings() -> list[tuple[str, dict]]:
    """(case name, listing) pairs; listing_nl.json reuses ID BB-1001, so it gets its own name."""
    listings = json.loads((SAMPLES / "listings_belbazaar.json").read_text(encoding="utf-8"))
    named = [(item["listing_id"], item) for item in listings]
    dutch = json.loads((SAMPLES / "listing_nl.json").read_text(encoding="utf-8"))
    if all(dutch["description"] != item["description"] for item in listings):
        named.append(("NL-sample", dutch))
    return named


def make_case(name: str, sample: dict, models_url: str, threshold: float) -> dict:
    listing = ListingIn(**{**sample, "include_note": True})
    text = listing_text(listing)  # as the gateway sends it (origin phrases removed)
    answer = call(f"{models_url}/candidates", {"text": text, "k": MAX_CITED})
    found = answer["candidates"]  # re-ranked order when the bundle has a re-ranker (#70)
    top = answer.get("top_score") or max(c["score"] for c in found)  # best cosine, as the gateway
    hazards = call(f"{models_url}/hazards", {"text": text})["hazards"]
    return {"case": name, "listing": f"{listing.title}. {listing.description}",
            "top_score": round(top, 3),
            "possible_match": top >= threshold, "hazards": hazards,
            "alerts": [{k: c[k] for k in ALERT_FIELDS if k in c} for c in found]}


def main() -> None:
    out, services = Path(sys.argv[1]), dict(arg.split("=", 1) for arg in sys.argv[2:])
    lines = []
    for service, url in services.items():
        threshold = float(call(f"{url}/model-info")["tags"]["verdict_threshold"])
        for name, sample in sample_listings():
            case = make_case(f"{name}-{service}", sample, url, threshold)
            lines.append(json.dumps(case, ensure_ascii=False) + "\n")
            print(case["case"], case["top_score"], [a["alert_id"] for a in case["alerts"]])
    out.write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
