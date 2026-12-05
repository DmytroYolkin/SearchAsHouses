# services/llm_guard

Writes the review note with the LLM behind guardrails G1-G8, with a template fallback when the LLM is off, fails or is blocked. `POST /review`. Built in #40-#45.

**LLM (decided in #3):** Azure OpenAI `gpt-4.1-mini` (1.35 s per note, about $0.38 per 1,000 notes). The tested alternative is a local Ollama model (`granite4:3b`, 4.3 s on the laptop GPU, 14.3 s on CPU).

`llm_spike.py` is the #3 comparison: one realistic test case (a Dutch listing, a hazard prediction, 3 real alerts), timed over 5 runs and checked against G4 (schema), G5 (citations) and G6 (wording). Its prompt and JSON schema are the first draft for #43. Commands run from `searchashouses/`:
- `python services/llm_guard/llm_spike.py ollama granite4:3b [--cpu]`
- `python services/llm_guard/llm_spike.py azure gpt-4.1-mini` (needs `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`)

## Guardrails (package `llm_guard/`)
| Guardrail | File | What |
|---|---|---|
| G1 input cleaning + PII removal (#40) | `g1_clean.py` | `clean(text)`: removes HTML (script/style blocks, tags, also tags hidden as entities), invisible and control characters; NFKC Unicode; e-mail -> `[email]`, Belgian/Dutch/French phone numbers -> `[phone]`; collapses whitespace; caps at 2,000 characters on a word boundary. Barcodes and model numbers stay. Returns the text and counts of what was removed (for G8), never the removed values |

Tests: `pytest searchashouses/tests/guardrails` (from the repo root).

## Guardrail G7: template fallback (#41)
`llm_guard/g7_fallback.py`:
- `make_note(hazards, candidates, llm_note)` returns `(note, source)` with source `"llm"` or `"template"`. It uses the template when `LLM_ENABLED=false` (also `0`, `no`, `off`), when there is no LLM function, or when the LLM raises an error.
- `fallback_note` fills the four note fields only from model facts:
  - `summary`: "Possible match with n Safety Gate alert(s): <id> (similarity x) ... Needs review by a compliance officer."
  - `hazard_plain`: the predicted risk types with their scores
  - `cited_alerts`: the top 3 candidates
  - `suggested_action`: always `review`

Tests: `pytest searchashouses/tests/guardrails/test_g7_fallback.py`.
