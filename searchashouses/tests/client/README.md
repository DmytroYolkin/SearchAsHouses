# tests/client

Plays BelBazaar's backend during testing (#52). Commands run from `searchashouses/`.

- `belbazaar_client.py`: sends `data/samples/listings_belbazaar.json` to the gateway's `/screen` and prints the verdict, the top alert, its score, the note source and the time.
  - `--url` sets the gateway; the default is `http://127.0.0.1:8080`, the k3d ingress. Use 127.0.0.1, not localhost: on Windows Python tries IPv6 first, and the k3d port only listens on IPv4, which added ~21 s per request.
  - `--no-note` screens without the LLM note.
  ```bash
  python tests/client/belbazaar_client.py
  ```
- `SearchAsHouses.postman_collection.json`: the same requests for Postman (`baseUrl` variable): `/health`, `/model-info`, `/screen` with and without the note, and a 422 example.
- The sample listings: 6 listings in Dutch, French and English.
  - 4 are written like real recent alerts: the Flying Tiger xylophone SR/03331/26, a Starlet gel nail polish SR/03232/26, the Lisciani carrot toy SR/03254/26 and the Piper K duck keyring SR/03243/26
  - 2 are normal products: an office chair and a frying pan
- `latency.py` (#53): N requests without the note (the 6 samples in turn, one at a time, after 5 warm-up requests). It prints p50, p95, the maximum and the mean, for the client round trip and for the gateway's `latency_ms`:
  ```bash
  python tests/client/latency.py --requests 200
  ```
  Measured (#53, after the #143 fix): p50 118 ms, **p95 149 ms**, max 179 ms. The gateway itself has p95 136 ms. Target p95 < 2 s: met.
