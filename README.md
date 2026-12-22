# Meowsformer

Meowsformer is a Vue 3 SPA with a FastAPI WebSocket backend that turns microphone speech into a matched cat-vocalisation sample.

## Architecture

```text
Vue 3 browser client
  │  16 kHz, 16-bit mono PCM frames plus JSON control messages
  ▼
FastAPI WS /ws/translate
  ├─ bounded in-memory PCM and Whisper intermediate transcription
  ├─ rolling speculative GPT-4o target tags
  ├─ parallel final Whisper transcription and speculative-cache reuse on stop
  └─ weighted tag-coverage scoring of 440 indexed samples; random pick among near-ties, one per cat, skipping recent picks
       └─ base64 WAV, tags, score, and reasoning returned to the client
```

The matcher scores `emotion`, `intent`, `acoustic`, and `social_context`. A matching `breed_preference` adds a clamped `0.05` boost. Legacy Flet, REST translation, DSP/PSOLA, ChromaDB, and RAG paths were removed from this mainline.

## Runtime endpoints

- `WS /ws/translate` streams transcription and final sample results.
- `GET /health` reports service and catalog readiness.
- `GET /stats` reports bounded in-process request counters, with optional persistence.
- When `static/ui/index.html` exists, `/`, `/about`, and `/privacy` use the Vue history fallback.

## Layout

- `main.py` creates the FastAPI app, lifespan, CORS policy, health, stats, and SPA fallback.
- `app/api/ws_endpoints.py` owns the WebSocket protocol and session lifecycle.
- `app/services/` contains transcription, target-tag generation, encoding, and matching.
- `app/schemas/ws_messages.py` defines the WebSocket payloads.
- `assets/audio_db/registry.json` and `tagged_samples.json` provide the 440-sample catalog.
- `src/ui/` contains the Vue 3, TypeScript, Vite, and Tailwind client.
- `tools/` contains dataset download, tag-building, and API-key checks.
- `tests/` contains offline Python tests. `src/ui/tests/` contains the frontend composable tests.

## Setup and local run

Requirements are Python 3.10+ (3.12 used for verification), npm, and an OpenAI API key. Node.js 20+ is sufficient for the production build. The frontend test command directly loads TypeScript and requires Node.js 22.18+ or 23.6+.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` in the repository root with at least `OPENAI_API_KEY`. Optional settings are `DEBUG_MODE`, `LLM_MODEL`, `WHISPER_LANGUAGE`, and `CORS_ALLOW_ORIGINS`; `LOG_FILE` selects an optional application log file, and `STATS_FILE` selects an optional persisted request-stats file. The frontend accepts `VITE_ADS_ENABLED` and `VITE_ADSENSE_SLOT_*` overrides, which are Vite build-time variables and must be set when the frontend is built. Ads are off unless `VITE_ADS_ENABLED=true`; the Docker image takes it as a build argument, and `fly.toml` sets it to `false`. `src/ui/public/ads.txt` is kept on purpose while ads are off: it only declares the authorised seller and loads nothing, and keeping it avoids a delay when ads are turned back on. `LOG_FILE` and `STATS_FILE` are unset by default so local runs do not create files in the worktree.

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

In another shell:

```bash
cd src/ui
npm ci
npm run dev
```

Vite serves `http://localhost:5173` and proxies `/ws`, `/health`, and `/stats` to port 8000. The metadata and tag index are tracked, but WAV payloads are required for `/ws/translate` to return a matching sound. Download them with `python -m tools.download_datasets` before local translation. Docker images also need `--build-arg FETCH_DATA=true` because the default is false.

## Verification

```bash
python -m unittest discover -s tests -p "test_*.py" -v
cd src/ui
npm test
npm run build
```

The latest local verification produced:

- Python `unittest`: 140 passed, 0 failed.
- Node frontend tests: 5 passed, 0 failed. Vue emitted `onUnmounted` warnings because the composable tests call `useStreamingTranslation()` directly without mounting a component, during composable setup at `src/ui/src/composables/useStreamingTranslation.ts:474`.
- `npm run build`: passed. Browserslist reported stale local `caniuse-lite` data, which does not fail the build.
- `bash scripts/run_e2e_test.sh`: available when `.env` contains a valid key and Docker or a local server is available. It was not run in this verification because it calls the external OpenAI service.

## Docker and Fly.io

The multi-stage `Dockerfile` builds `src/ui` into `static/ui` and runs Uvicorn on `PORT=8080`. Runtime images need the Linux `libsndfile1` package, which `soundfile` uses to wrap microphone audio in an in-memory WAV for transcription. `requirements-docker.txt` omits test and dataset-building dependencies. `FETCH_DATA=true` downloads the audio corpus during image build. Set `OPENAI_API_KEY` through Fly secrets or an environment file, never in the image.

```bash
docker build --build-arg FETCH_DATA=true -t meowsformer .
docker run --rm -p 8000:8080 --env-file .env meowsformer
fly secrets set OPENAI_API_KEY=sk-...
fly deploy
```

Pushes to `main` trigger `.github/workflows/fly-deploy.yml`. Before a deployment, verify `/health`, the SPA routes, and a real WebSocket session. Fly health checks do not prove that the OpenAI dependency, microphone permissions, or audio corpus are usable.

## Current status and risks

The Vue 3 plus FastAPI `/ws/translate` mainline is implemented and locally verified.

Remaining risks are explicit. `WS /ws/translate` and `/stats` have no authentication, rate limiting, or WebSocket Origin check, so callers with network access can consume OpenAI spend. Fly.io can scale to zero while the client waits up to 25 seconds for a WebSocket connection. Browser capture requires HTTPS or localhost and uses the deprecated `ScriptProcessorNode`. Runtime translation requires a valid, reachable OpenAI API and incurs external latency and cost. The service keeps audio and speculative state in process, so a restart loses active sessions and optional stats are not a durable analytics store. The bounded 60-second PCM buffer rejects the utterance with `buffer_limit_reached`; the client auto-stops capture and sends stop. The E2E script needs credentials and an external service, so unit and frontend test passes do not establish end-to-end provider health. The Node composable tests currently produce Vue `onUnmounted` warnings from their test harness. The Docker build's optional dataset download depends on Zenodo availability.

Detailed historical reports remain under `docs/batch-reports/`. The files in `docs/` are maintained as focused companion references and must agree with this README.
