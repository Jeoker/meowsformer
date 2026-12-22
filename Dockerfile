# Meowsformer — FastAPI + Vue 3 (Vite) multi-stage image
#
# - Stage ui-builder: builds src/ui → static/ui (served with SPA history fallback by main.py)
# - Stage app: Python 3.12 + libsndfile1 (soundfile wraps microphone PCM as WAV for transcription)
# - requirements-docker.txt: runtime-only dependencies (no offline librosa/zenodo-get)
#
# Optional: fetch Zenodo cat-vocalization corpora at build time so matched WAVs exist on disk:
#   docker build --build-arg FETCH_DATA=true -t meowsformer .
#
# syntax=docker/dockerfile:1

# ── Vue 3 (Vite) ───────────────────────────────────────────────────────────
FROM node:20-bookworm-slim AS ui-builder
WORKDIR /ui
COPY src/ui/package.json src/ui/package-lock.json ./
RUN npm ci
COPY src/ui/ ./
ARG VITE_ADS_ENABLED=false
RUN npm run build
RUN mkdir -p /out/static && mv dist /out/static/ui

# ── FastAPI ────────────────────────────────────────────────────────────────
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-docker.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Place built Vue SPA assets where main.py serves them
COPY --from=ui-builder /out/static/ui ./static/ui

ARG FETCH_DATA=false
RUN if [ "$FETCH_DATA" = "true" ]; then \
      pip install --no-cache-dir zenodo-get \
      && python -m tools.download_datasets \
      && pip uninstall -y zenodo-get; \
    fi

RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

# Fly.io injects PORT; default 8080 locally
ENV PORT=8080
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
