"""Measure how many real LLM notes get through G4 -> G5 -> G6 (#183).

The cases come from note_cases.py (data/samples/note_cases.jsonl): per sample listing and models
service, what llm-guard's /review gets (listing text, hazards, top 3 alerts). Each case is sent
`--runs` times to the real LLM (Azure OpenAI, env AZURE_OPENAI_* from the repo's .env); a note
passes when G4 accepts its shape, G5 finds only retrieved alert IDs and G6 finds no conclusion
word and the "possible match" wording. The same chain as llm-guard's /review, without G1/G2
(the cases are normal listings) and without the template fallback. The total is printed for all
cases and for the possible matches only (the gateway asks no note for a no_match).

Run from searchashouses/services/llm_guard/:
  python note_check.py ../../data/samples/note_cases.jsonl --runs 3 [--show-failures]
Cost: one gpt-4.1-mini call per run (~$0.0004), two when the answer does not fit the schema.
HTTP 429 (the deployment's 10k tokens per minute) waits and tries again.
"""

import argparse
import json
import os
import time
import urllib.error
from collections import Counter
from pathlib import Path

from llm_guard import g4_llm
from llm_guard.g1_clean import clean
from llm_guard.g5_citations import check_citations
from llm_guard.g6_wording import check_wording


def load_env(path: Path) -> None:
    """Put the AZURE_OPENAI_* lines of .env into os.environ (values are never printed)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("AZURE_OPENAI_") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"'))


def patient(complete, tries: int = 6):
    """Wrap complete() so HTTP 429 (deployment rate limit, 10k tokens/min) waits and retries.

    Only for this measurement: many calls in a row hit the limit, which says nothing about G6.
    """

    def call(chat: list[dict]) -> str:
        for _ in range(tries - 1):
            try:
                return complete(chat)
            except urllib.error.HTTPError as error:
                if error.code != 429:
                    raise
                time.sleep(int(error.headers.get("Retry-After") or 10) + 1)
        return complete(chat)  # the last try: a 429 now is raised

    return call


def check(case: dict, complete) -> tuple[bool, str, dict | None]:
    """(passed, reason, note) for one LLM run of one case."""
    try:
        note = g4_llm.llm_note(clean(case["listing"]).text, case["hazards"], case["alerts"],
                               complete)
        return True, "ok", check_wording(check_citations(note, case["alerts"]))
    except Exception as error:  # NoteRejected, CitationError, WordingError, HTTP errors
        return False, f"{type(error).__name__}: {error}"[:200], None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--show-failures", action="store_true")
    args = parser.parse_args()
    load_env(Path(__file__).resolve().parents[3] / ".env")
    complete = patient(g4_llm.azure_client())
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    counts = {"all": [0, 0], "possible matches": [0, 0]}  # [passed, total]
    reasons = Counter()
    for case in cases:
        results = [check(case, complete) for _ in range(args.runs)]
        ok = sum(r[0] for r in results)
        for group in ("all", "possible matches") if case.get("possible_match") else ("all",):
            counts[group][0] += ok
            counts[group][1] += len(results)
        label = "" if case.get("possible_match") else "  (no_match: no note in practice)"
        print(f"{case['case']:<24} {ok}/{len(results)}{label}")
        for good, reason, _ in results:
            if not good:
                reasons[reason.split(":")[0]] += 1
                if args.show_failures:
                    print(f"    {reason}")
    for group, (passed, total) in counts.items():
        print(f"{group}: passed {passed}/{total} = {passed / max(total, 1):.0%}")
    print(f"failures {dict(reasons)}")


if __name__ == "__main__":
    main()
