FROM node:20-slim AS frontend
WORKDIR /app/frontend
RUN npm install -g pnpm
COPY frontend/package.json frontend/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY frontend/ ./
RUN pnpm build

FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api/ ./api/
COPY pipeline/ ./pipeline/
COPY --from=frontend /app/frontend/dist ./frontend/dist
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
