# ProfTalk

McMaster University professor and course chatbot backed by RateMyProfessors data.

## Setup

Requires an `ANTHROPIC_API_KEY` in `.env`.

```bash
python -m pipeline.run all       # scrape → normalize → ingest → embed
uvicorn api.main:app --reload    # API at localhost:8000
cd frontend && pnpm install && pnpm dev  # frontend at localhost:5173
```

## Pipeline

```bash
python -m pipeline.run scrape     # fetch professors from RMP
python -m pipeline.run fetch      # fetch reviews
python -m pipeline.run normalize  # resolve course codes
python -m pipeline.run ingest     # build CSVs
python -m pipeline.run embed      # build vector store
python -m pipeline.run all        # all of the above
```

## Deployment

Push to `main`. GitHub Actions builds the Docker image and restarts the container on the VPS.

First-time VPS setup: copy `docker-compose.yml`, `settings.yaml`, `.env`, and `data/` to `/opt/proftalk/`, then `docker compose up -d`.

Caddyfile:
```
yourdomain.com {
    handle_path /projects/proftalk* {
        reverse_proxy localhost:8001
    }
}
```
