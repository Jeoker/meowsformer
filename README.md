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
  └─ deterministic weighted Jaccard matching against 483 indexed samples
       └─ base64 WAV, tags, score, and reasoning returned to the client
```

The matcher scores `emotion`, `intent`, `acoustic`, and `social_context`. A matching `breed_preference` adds a clamped `0.05` boost. Legacy Flet, REST translation, DSP/PSOLA, ChromaDB, and RAG paths were removed from this mainline.

## Runtime endpoints

- `WS /ws/translate` streams transcription and final sample results.
- `GET /health` reports service and catalog readiness.
- `GET /stats` reports bounded in-process request counters, with optional persistence.
- When `static/ui/` exists, `/`, `/about`, and `/privacy` use the Vue history fallback.

## Layout

- `main.py` creates the FastAPI app, lifespan, CORS policy, health, stats, and SPA fallback.
- `app/api/ws_endpoints.py` owns the WebSocket protocol and session lifecycle.
- `app/services/` contains transcription, target-tag generation, encoding, and matching.
- `app/schemas/ws_messages.py` defines the WebSocket payloads.
- `assets/audio_db/registry.json` and `tagged_samples.json` provide the 483-sample catalog.
- `src/ui/` contains the Vue 3, TypeScript, Vite, and Tailwind client.
- `tests/` contains offline Python tests. `src/ui/tests/` contains the frontend composable tests.

## Setup and local run

Requirements are Python 3.10+ (3.12 used for verification), Node.js 20+, npm, and an OpenAI API key.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` in the repository root with at least `OPENAI_API_KEY`. Optional settings are `LLM_MODEL`, `WHISPER_LANGUAGE`, `CORS_ALLOW_ORIGINS`, `LOG_FILE`, and `STATS_FILE`. The last two are unset by default so local runs do not create files in the worktree.

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

In another shell:

```bash
cd src/ui
npm ci
npm run dev
```

Vite serves `http://localhost:5173` and proxies `/ws`, `/health`, and `/stats` to port 8000. The metadata and tag index are tracked. Download WAV payloads only when local playback is needed with `python -m tools.download_datasets`.

## Verification

```bash
python -m unittest discover -s tests -p "test_*.py" -v
cd src/ui
npm test
npm run build
```

Verification on 2026-12-20 at commit `8ab601558d3e25c9d178c13370154ae25b019610` produced:

- Python `unittest`: 121 passed, 0 failed.
- Node frontend tests: 4 passed, 0 failed. Vue emitted lifecycle warnings because the composable tests invoke teardown outside a mounted component.
- `npm run build`: passed. Browserslist reported stale local `caniuse-lite` data, which does not fail the build.
- `bash scripts/run_e2e_test.sh`: available when `.env` contains a valid key and Docker or a local server is available. It was not run in this verification because it calls the external OpenAI service.

## Docker and Fly.io

The multi-stage `Dockerfile` builds `src/ui` into `static/ui` and runs Uvicorn on `PORT=8080`. `requirements-docker.txt` omits test and dataset-building dependencies. `FETCH_DATA=true` downloads the audio corpus during image build. Set `OPENAI_API_KEY` through Fly secrets or an environment file, never in the image.

```bash
docker build -t meowsformer .
docker run --rm -p 8000:8080 --env-file .env meowsformer
fly secrets set OPENAI_API_KEY=sk-...
fly deploy
```

Before a deployment, verify `/health`, the SPA routes, and a real WebSocket session. Fly health checks do not prove that the OpenAI dependency, microphone permissions, or audio corpus are usable.

## Current status and risks

The Vue 3 plus FastAPI `/ws/translate` mainline is implemented and locally verified at the commit above. The branch is unpushed and has no deployment approval in this documentation task.

Remaining risks are explicit. Runtime translation requires a valid, reachable OpenAI API and incurs external latency and cost. The service keeps audio and speculative state in process, so a restart loses active sessions and optional stats are not a durable analytics store. The bounded 60-second PCM buffer truncates longer recordings. The E2E script needs credentials and an external service, so unit and frontend test passes do not establish end-to-end provider health. The browser tests currently produce Vue `onUnmounted` warnings from their test harness. The Docker build's optional dataset download depends on Zenodo availability.

Detailed historical reports remain under `docs/batch-reports/`. The files in `docs/` are maintained as focused companion references and must agree with this README.
