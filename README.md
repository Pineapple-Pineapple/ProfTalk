# ProfTalk

A natural-language chatbot for McMaster University students to ask questions about professors and courses, backed by RateMyProfessors data.

<!-- demo screenshot/gif here -->

## How it works
1) You type a question (e.g. `"is Emil a harsh grader?"` or `"easiest first year business course"`)
2) Claude Haiku classifies the intent — semantic, ranking, lookup, comparison, or off-topic
3) The query is routed to the appropriate handler based on intent
4) ChromaDB retrieves the most relevant review documents via vector similarity search
5) A cross-encoder reranks the retrieved documents for precision
6) RMP rating headers are injected to ground the model against sarcastic reviews
7) Claude Haiku synthesizes a direct answer from the context

## Technologies
- **Claude Haiku** — intent classification and answer synthesis
- **ChromaDB** — vector store for professor and course review documents
- **sentence-transformers/all-mpnet-base-v2** — review embeddings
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

3. Run the data pipeline:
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
python -m pipeline.run scrape     — fetch professors from RateMyProfessors
python -m pipeline.run fetch      — fetch reviews for each professor
python -m pipeline.run normalize  — resolve freeform course codes to canonical codes
python -m pipeline.run ingest     — build structured CSVs from raw JSON
python -m pipeline.run embed      — build ChromaDB vector store
python -m pipeline.run all        — run all of the above
```
