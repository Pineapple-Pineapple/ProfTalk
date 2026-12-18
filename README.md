# ProfTalk

A natural-language chatbot for McMaster University students to ask questions about professors and courses, backed by RateMyProfessors data.

<!-- demo screenshot/gif here -->

## How it works
1) You type a question (e.g. `"is Emil a harsh grader?"` or `"easiest first year business course"`)
2) Claude Haiku classifies the intent — semantic, ranking, lookup, comparison, or off-topic
3) The query is routed to the appropriate handler based on intent
4) Hybrid search retrieves the most relevant review documents: ChromaDB vector similarity plus BM25 keyword
   search, fused with Reciprocal Rank Fusion (see [Retrieval benchmark](#retrieval-benchmark))
5) A cross-encoder reranks the retrieved documents for precision
6) RMP rating headers are injected to ground the model against sarcastic reviews
7) Claude Haiku synthesizes a direct answer from the context

## Retrieval benchmark

Embedding search alone missed the right professor entirely (not in the top 20) for **35% of simple
questions** like "is professor Kahl a hard marker": embeddings are weak on rare names and course codes.
Adding BM25 keyword search (hybrid retrieval) raised that to **99% in the top 20** and **61% → 87%** ranked
first on 300 generated questions, and **97% → 100%** on the hand-written golden set, for 1.2 s of startup
time. On 48 new queries written from the actual reviews of randomly sampled professors, the gap is largest
for professors with only 2-6 ratings (7/18 → 17/18 in the top 20) and for name-free paraphrased questions
(9/24 → 16/24). Method, all numbers and limitations: [bench/README.md](bench/README.md).

![Retrieval results](bench/results/retrieval.png)

## Open-ended questions (agent mode)

The classic pipeline maps every question onto ~20 fixed intent fields, so anything those fields can't
express is silently simplified ("software engineering **only**", "most reviews in 2025", "harder than 4 but
best rated"). With `query_mode: agent` in `settings.yaml`, questions instead go to a tool-using Claude agent
(`api/agent.py`) that can:

- **`run_sql`**: query the ratings data with read-only DuckDB SQL (professors, reviews, courses, plus
  per-professor-per-course and per-prefix stats). A statement-type check allows only a single `SELECT`;
  file/network access is disabled; queries time out after 5 s and return at most 50 rows.
- **`search_reviews`**: hybrid keyword + embedding search over review text, reranked, optionally filtered to
  professors or a course, so numeric answers come back with what students actually said.
- **`find_professor`**: resolve misspelled names and nicknames with the existing resolver.

On 14 structured questions with answers computed independently in pandas (`bench/agent_eval.py`), the agent
answered **14/14** correctly vs. **6/14** for the classic pipeline, at **~13 s** and **~$0.04** per question
(Claude Opus 5.5) vs. ~6 s for the classic path. The agent now runs on **Claude Sonnet 5.5**, which matched
Opus on all 14 (and led with the right answer on all 14) at ~5 s and ~$0.009 per question; Haiku 5.5 was cheaper
still but led with the wrong answer on 2 of 14 ([bench/results/agent_models.md](bench/results/agent_models.md)). The questions were chosen to need structure the classic
intent fields lack, so this shows coverage, not that the agent is better on every question. Results:
[bench/results/agent_eval.md](bench/results/agent_eval.md). If the agent errors, the request falls back to
the classic pipeline.

## Technologies
- **Claude Sonnet 5.5** — the tool-use agent
- **Claude Haiku** — answer synthesis on the classic path
- **ChromaDB** — vector store for professor and course review documents
- **sentence-transformers/all-mpnet-base-v2** — review embeddings
- **BM25 + Reciprocal Rank Fusion** — keyword search fused with vector search (`api/hybrid.py`)
- **cross-encoder/ms-marco-MiniLM-L-6-v2** — reranking
- **FastAPI** — backend API
- **React + Vite** — frontend
- **RateMyProfessors** — review data source
- **McMaster Academic Calendar** — canonical course codes and descriptions

## Getting Started

### Prerequisites
- Python 3.11+
- Node.js + pnpm
- An [Anthropic](https://console.anthropic.com) API key

### Setup

1. Clone the repo and install dependencies:
   ```bash
   git clone https://github.com/Pineapple-Pineapple/ProfTalk
   cd ProfTalk
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   cd frontend && pnpm install && cd ..
   ```

2. Copy the example env file and fill in your API key:
   ```bash
   cp .env.example .env
   ```

3. Build the data (first time; afterwards use `refresh`):
   ```bash
   python -m pipeline.run all
   ```

4. Start the API and frontend:
   ```bash
   uvicorn api.main:app --reload
   cd frontend && pnpm dev
   ```

#### Environment Variables
| Variable | Description |
|---|---|
| `ANTHROPIC_API_KEY` | [Anthropic](https://console.anthropic.com) API key |

#### Pipeline Commands
```
python -m pipeline.run refresh    — incremental update: fetch what changed, rebuild, swap in safely
python -m pipeline.run status     — when the live data was published / last checked, and what changed
python -m pipeline.run rollback   — restore the data from before the last refresh
python -m pipeline.run all        — full rebuild from scratch, in place (first-time setup)
```
Individual steps for debugging: `scrape`, `fetch`, `normalize`, `ingest`, `embed [--full]`.

#### Keeping the data fresh
The server refreshes itself: `.github/workflows/refresh-data.yml` runs `pipeline.run refresh` on the VPS every
Monday (or on demand from the Actions tab), then restarts the API only if new data was published. No manual
pull or ingest step.

`refresh` is incremental and safe to interrupt:
- **Fetches only what changed.** Reviews are refetched only for professors who are new, whose rating count
  changed, or who haven't been re-checked in `refresh_max_age_days` (default 30, which catches edited or
  removed reviews). Progress is checkpointed, so a crashed run resumes where it stopped.
- **Re-embeds only what changed.** Each chunk in the vector store carries a content hash; unchanged chunks
  are kept, changed ones are re-embedded, and removed ones are deleted. A full rebuild is `--full`.
- **Never leaves the live data half-built.** Everything is built in `data/.staging`, sanity-checked (no
  empty data, no drop of more than 20% in professors, reviews or documents, which usually means a bad
  upstream response), then swapped in. The previous version is kept for `rollback`.
- **Limits and a budget.** 10 questions a day per browser (5 on Sonnet, then 5 on Haiku) and a monthly dollar budget
  measured from real token usage: Sonnet until $8, Haiku until $10, then off until next month (`api/limits.py`).
- **Robust HTTP.** One RateMyProfessors client with rate limiting and retries with exponential backoff on
  network errors, 429 and 5xx responses (honoring `Retry-After`).
- **Stable ids.** Review ids are content hashes rather than random UUIDs, so the same review keeps its id
  across runs.

Optional `settings.yaml` keys: `refresh_max_age_days` (30), `refresh_max_drop` (0.2), `rmp_request_delay`
(0.2 seconds).
