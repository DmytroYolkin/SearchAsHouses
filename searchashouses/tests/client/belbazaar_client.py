"""BelBazaar test client (#52): send sample listings to the gateway's /screen and print the result.

Plays BelBazaar's backend during testing. Standard library only.
    python tests/client/belbazaar_client.py                       # http://127.0.0.1:8080 (ingress)
    python tests/client/belbazaar_client.py --url http://localhost:8000 --no-note
Run from searchashouses/. Reads data/samples/listings_belbazaar.json by default.
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples" / "listings_belbazaar.json"


def screen(url: str, listing: dict, include_note: bool, timeout: float = 30) -> tuple[dict, float]:
    """POST one listing to /screen; returns the answer and the round-trip time in seconds."""
    body = json.dumps({**listing, "include_note": include_note}).encode()
    request = urllib.request.Request(f"{url}/screen", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        answer = json.loads(response.read())
    return answer, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # 127.0.0.1, not localhost: on Windows Python tries IPv6 (::1) first and the k3d port only
    # listens on IPv4, which added ~21 s to every request (#52).
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="gateway base URL")
    parser.add_argument("--file", default=str(SAMPLES), help="JSON list of listings")
    parser.add_argument("--no-note", action="store_true", help="screen without the LLM note")
    args = parser.parse_args()

    listings = json.loads(Path(args.file).read_text(encoding="utf-8"))
    print(f"{'listing':9s} {'lang':4s} {'verdict':15s} {'top alert':14s} {'score':>6s} "
          f"{'note':13s} {'time':>7s}")
    for listing in listings:
        answer, seconds = screen(args.url, listing, include_note=not args.no_note)
        top = answer["candidates"][0] if answer["candidates"] else {"alert_id": "-", "score": 0}
        print(f"{listing['listing_id']:9s} {listing.get('language', '?'):4s} "
              f"{answer['verdict']:15s} {top['alert_id']:14s} {answer['top_score'] or 0:6.3f} "
              f"{answer['note_source']:13s} {seconds:6.2f}s")
        if answer["note"]:
            print(f"          note: {answer['note']['summary']}")


if __name__ == "__main__":
    main()
