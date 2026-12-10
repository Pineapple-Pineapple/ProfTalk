# Answer-quality session — summary

**Branch:** `feat/answer-quality` (off `test/suite`; not merged). Date: 2026-05-31.

Goal: make the app correctly answer any kind of prompt. Approach: chunking re-embed + a
broad end-to-end probe across every prompt category, fixing the failures it surfaced.

## What changed

### 1. Embedding-truncation fix (re-embed)
`pipeline/embed.py` now splits each professor/course document into ≤350-token chunks so
the whole chunk is embedded. Before, ~66% of documents exceeded all-mpnet-base-v2's
384-token window and were silently truncated before the vector was computed.

- Docs: 7,674 → 18,988 (smaller, fully-embedded chunks).
- Docs over 384 tokens: 66% → **0.1%** (build-time), 0/826 sampled in the store.
- Review→professor findability recall@8: 0.287 → 0.333 (modest — many reviews are
  generic and prof identity lives in the never-truncated header).
- Vector store was rebuilt in place; a backup of the old store is at
  `/tmp/proftalk_vector_db_backup` (will not survive a reboot).

### 2. Routing/handler fixes (`api/query.py`, `api/logic.py`)
Found by the probe; each is deterministic and data-grounded:

- **First-name-only / swapped names** — "how is Wolfram as a professor?" returned random
  profs because the classifier tagged the first name "Wolfram" as a last name. Now each
  name token is matched against BOTH name columns. ("is Emil good?" already worked.)
- **Bare / mistyped course codes** — "is 1za3 hard?" returned LATIN 1Z03 because the
  intent model mangled the code. Now a code typed literally in the query (`1za3`,
  `COMPSCI 2DM3`) is extracted by regex and trusted over the model's guess (only when it
  resolves to a real course). Extracted into `logic.raw_course_code` with unit tests.
- **Empty department filter** — "who's good and also an easy marker in math?" errored
  because the model emitted a department string that didn't exactly match the stored
  value, so the filtered search returned nothing. Now an empty dept-filtered search falls
  back to unfiltered instead of erroring.

### 3. Test suite updates (`tests/`)
- Replaced the now-obsolete tail-of-document retrieval metric with **review→professor
  findability** and a direct **embedding-budget guard** (`test_chunks_fit_embedding_budget`).
- Added unit coverage for bare-code extraction; added first-name and bare-code regression
  queries to the intent/smoke fixtures.
- Baselines: `golden_recall` 0.95 (measured 1.00), `review_recall` 0.28 (0.333),
  `review_mrr` 0.22 (0.275); intent `kind` 0.79 / `target` 0.90 (measured 0.893 / 1.00).
- All layers green: 29 unit pass; gated retrieval 3/3 pass; gated intent passes.

## Verified working (broad probe, ~45 prompts)
First-name-only, last-name-only, bare codes (`2lc3`, `1za3`), messy codes (`cs 2lc3`),
explicit codes, typos (`Sekrinski`, `Janiki`), rankings (best/worst/avoid/easiest/
hardest per dept), course rankings, who-teaches (incl. by topic, "operating systems"),
2-way comparisons (incl. correctly flagging a prof who doesn't teach the named course),
course-quality, disambiguation (Chen → 9 options), unknown profs/courses (graceful),
off-topic rejection, level-scoped rankings, dept-scoped semantic.

## Known limitation (documented, not fixed — per "document and skip")
- **3-way+ comparison**: "compare Kahl, Janicki, and Sekerinski" compares only the first
  two professors. `_handle_comparison` is 2-way by design; it still returns a useful
  answer but silently omits the third. Generalizing to N-way risks the solid 2-way path
  and was deferred.

## Minor, left as-is
- A bare greeting ("hi") or single word ("professors") returns the off-topic message.
- For an unknown named professor, the answer leads with "I don't have X" but may list a
  few unrelated professors retrieved semantically. This semantic fallback is deliberately
  kept because it also rescues typos (e.g. "Sekrinski" → Emil Sekerinski).

## To run the evals
- `pytest` — unit (free). `pytest --run-retrieval` — retrieval (loads Chroma, no API).
- `pytest --run-intent` — intent (needs `ANTHROPIC_API_KEY`; it's in `.env`).
- `pytest --run-smoke` — end-to-end (needs `uvicorn api.main:app --port 8000`).
