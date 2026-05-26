# ProfTalk

McMaster University professor and course chatbot backed by RateMyProfessors data. Ask questions in plain English — teaching style, easiest courses, who to avoid, course prerequisites, and more.

## Stack

- **Backend** — FastAPI + ChromaDB + LangChain + Claude Haiku (intent + synthesis)
- **Embeddings** — `sentence-transformers/all-mpnet-base-v2` + cross-encoder reranking
- **Frontend** — React + Vite, served as static files from FastAPI
- **Data** — Scraped from RateMyProfessors and McMaster Academic Calendar

## Running locally

```bash
cp settings.yaml settings.yaml  # edit models/thresholds as needed
python -m pipeline.run all       # scrape → normalize → ingest → embed
uvicorn api.main:app --reload    # start API at localhost:8000
cd frontend && pnpm install && pnpm dev  # start frontend at localhost:5173
```

Requires an `ANTHROPIC_API_KEY` in `.env`.

## Pipeline commands

```bash
python -m pipeline.run scrape     # fetch professors from RMP
python -m pipeline.run fetch      # fetch reviews for each professor
python -m pipeline.run normalize  # resolve RMP course codes to canonical codes
python -m pipeline.run ingest     # build CSVs from raw JSON
python -m pipeline.run embed      # build ChromaDB vector store
python -m pipeline.run all        # run all of the above
```

## Settings

All tunable parameters are in `settings.yaml`. Two preset configs are included:

- `settings.yaml` — premium (Sonnet synthesis, wider retrieval)
- `settings-economy.yaml` — economy (Haiku only, tighter budgets)

Copy whichever you want to `settings.yaml` before starting. Embed-time settings (`teaching_sample_n`, etc.) require re-running `pipeline embed` to take effect.

## Deployment

Deployments are automated via GitHub Actions on push to `main`. The workflow builds a Docker image, pushes it to GHCR, and restarts the container on the VPS.

### First-time VPS setup

```bash
mkdir -p /opt/proftalk
# copy docker-compose.yml, settings.yaml, .env, and data/ to /opt/proftalk/
docker compose -f /opt/proftalk/docker-compose.yml up -d
```

Add to Caddyfile:

```
yourdomain.com {
    reverse_proxy 127.0.0.1:8000
}
```

### GitHub secrets required

| Secret | Value |
|---|---|
| `VPS_HOST` | Your VPS IP or hostname |
| `VPS_SSH_KEY` | Private SSH key with root access |
