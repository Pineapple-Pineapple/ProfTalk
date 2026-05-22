# ProfTalk
Ask questions about McMaster University professors, powered by RateMyProfessors data and a RAG pipeline.

**Examples**
- *"Who's the best professor in Computer Science?"*
- *"Who explains concepts most clearly in the Math department?"*
- *"Who is the most lenient marker in Engineering?"*
- *"Who's good for someone who struggles with theory?"*

---

## How it works

Professor reviews are scraped from RateMyProfessors, embedded into a local ChromaDB vector store, and retrieved semantically at query time. A language model synthesises the results into a natural answer with citations.

Structured queries (department, rating) use metadata filters. Subjective queries (teaching style, difficulty) use semantic search over review text. Most questions use both.

Runs entirely locally — no cloud APIs or external services required.

---

## Stack

- **Backend** — FastAPI, LangChain, ChromaDB (local), sentence-transformers
- **LLM** — Gemma4 via Ollama (local)
- **Frontend** — React + Vite
- **Data source** — RateMyProfessors GraphQL API (unofficial)

---

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) with Gemma4 pulled: `ollama pull gemma4`

---

## Setup

```bash
git clone https://github.com/Pineapple-Pineapple/ProfTalk
cd ProfTalk

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env if Ollama is running on a non-default port or you want a different model
```

## Running

```bash
# Make sure Ollama is running
ollama serve

# In a separate terminal
uvicorn main:app --reload
```

API available at `http://localhost:8000`. Docs at `http://localhost:8000/docs`.

---

## Project structure

```
ProfTalk/
├── main.py          # FastAPI app + endpoints
├── prof_db/         # Local ChromaDB vector store (git-ignored)
├── requirements.txt
├── .env.example
└── frontend/        # React + Vite (TODO)
```
