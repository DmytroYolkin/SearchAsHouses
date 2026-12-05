"""Measure /screen latency without the LLM note (#53): N requests, then p50, p95 and the maximum.

Run from searchashouses/ against the cluster's ingress:
    python tests/client/latency.py --requests 200
The listings of data/samples/listings_belbazaar.json are sent in turn, one request at a time
(like BelBazaar's backend screening new listings), with include_note false.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from belbazaar_client import SAMPLES, screen  # noqa: E402


def percentile(values: list[float], q: float) -> float:
    """The q-th percentile (0-100), nearest-rank method."""
    ordered = sorted(values)
    rank = max(1, round(q / 100 * len(ordered)))
    return ordered[rank - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=5, help="requests before measuring")
    args = parser.parse_args()

    listings = json.loads(SAMPLES.read_text(encoding="utf-8"))
    for i in range(args.warmup):
        screen(args.url, listings[i % len(listings)], include_note=False)
    client, server = [], []
    for i in range(args.requests):
        answer, seconds = screen(args.url, listings[i % len(listings)], include_note=False)
        client.append(seconds * 1000)
        server.append(answer["latency_ms"])
    for name, values in (("client round trip", client), ("gateway latency_ms", server)):
        print(f"{name:19s} n={len(values)}  p50={percentile(values, 50):7.1f} ms  "
              f"p95={percentile(values, 95):7.1f} ms  max={max(values):7.1f} ms  "
              f"mean={statistics.mean(values):7.1f} ms")
    p95 = percentile(client, 95)
    print(f"target p95 < 2000 ms: {'met' if p95 < 2000 else 'NOT met'} ({p95:.0f} ms)")


if __name__ == "__main__":
    main()
