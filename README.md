# Meowsformer

Meowsformer translates human speech into real, research-backed cat vocalisations over a real-time WebSocket pipeline.

## Architecture

Meowsformer runs a single mainline stack: **Vue 3 (Vite + TypeScript + Tailwind CSS)** paired with a **FastAPI WebSocket backend (`/ws/translate`)**.

```text
Browser (Vue 3 SPA)
  │  16 kHz 16-bit mono PCM chunks + JSON control messages
  ▼
WS /ws/translate (FastAPI)
  ├── Non-blocking intermediate Whisper transcription (in-memory WAV, bounded PCM, error backoff)
  ├── Rolling speculative GPT-4o target-tag generation (4 dimensions: emotion, intent, acoustic, social_context)
  ├── Parallel stop finalization (final Whisper + speculative cache check)
  └── Deterministic weighted Jaccard matcher over 483 CatMeows samples (+0.05 optional breed boost, clamped to 1.0)
        └── Base64 WAV + matched tags + reasoning → Vue audio preview
```

### Runtime Endpoints

- `WS /ws/translate` — real-time speech-to-cat-sound translation
- `GET /health` — health and catalog readiness probe (`status`, `app`, `samples_loaded`)
- `GET /stats` — in-process request counter summary (with bounded path cardinality and opt-in persistence)
- `GET /*` — Vue 3 SPA static assets with history fallback for client-side routes (`/`, `/about`, `/privacy`) when `static/ui/` is built

## Project Layout

```text
main.py                                 FastAPI app factory, lifespan, CORS, health, stats, SPA fallback
app/
  api/ws_endpoints.py                   /ws/translate handler, session lifecycle, rolling speculative execution
  core/config.py                        Pydantic settings (.env)
  core/api_client.py                    OpenAI / AsyncOpenAI / AsyncInstructor factories
  data/meow_catalog.py                  Tag taxonomy and rule-based sample tagger
  schemas/ws_messages.py                WebSocket protocol & TargetTagSet Pydantic schemas
  services/sample_matcher.py            Normalized 4-dimension weighted Jaccard matcher + breed boost clamp
  services/sound_selection_service.py   Async LLM target-tag generation, speculative cache, WAV encoding
  services/streaming_transcription_service.py  Bounded PCM buffer, in-memory WAV, Whisper error backoff
  request_stats.py                      In-process counters with optional atomic JSON persistence
assets/audio_db/
  registry.json                         483 indexed CatMeows metadata records
  tagged_samples.json                   Pre-built multi-dimensional sample tags used at runtime
src/ui/                                 Vue 3 + TypeScript + Vite + Tailwind SPA
tools/
  download_datasets.py                  Zenodo dataset downloader, safe archive extractor, registry builder
  build_tags.py                         Offline acoustic + metadata tagger (builds tagged_samples.json)
  test_api_key.py                       OpenAI API key connectivity check
tests/                                  Focused unittest suite (no real API calls)
```

## Local Development

### Prerequisites

- Python 3.12 (3.10+ supported)
- Node.js 20+ and npm
- OpenAI API key

### Backend Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` in the repository root:

```env
OPENAI_API_KEY=sk-your-key-here
LLM_MODEL=gpt-4o
WHISPER_LANGUAGE=
DEBUG_MODE=false
# Optional comma-separated origins (defaults to local Vite dev origins)
CORS_ALLOW_ORIGINS=
# Optional file paths (unset by default so runtime/tests do not pollute the worktree)
LOG_FILE=
STATS_FILE=
```

Download the cat vocalisation audio corpus if you need playable WAV files locally (metadata and `tagged_samples.json` are already tracked):

```bash
python -m tools.download_datasets
# Optional: rebuild assets/audio_db/tagged_samples.json from registry.json + WAVs
python -m tools.build_tags
```

Start the FastAPI backend:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend Setup

```bash
cd src/ui
npm ci
npm run dev
```

Vite runs on `http://localhost:5173` and proxies `/ws`, `/health`, and `/stats` to `http://localhost:8000`.

## Testing & Verification

### Backend Unit Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

### Frontend Typecheck & Production Build

```bash
cd src/ui
npm run build
```

`npm run build` runs `vue-tsc --noEmit && tsc --noEmit -p tsconfig.node.json && vite build` without emitting `vite.config.js` or `vite.config.d.ts`.

### E2E Smoke Test (Docker or Local)

```bash
bash scripts/run_e2e_test.sh
```

## Docker & Fly.io

The multi-stage `Dockerfile` builds `src/ui` into `static/ui` and installs the slim runtime dependency set from `requirements-docker.txt`. The container listens on `PORT=8080`:

```bash
docker build --build-arg FETCH_DATA=true -t meowsformer .
docker run --rm -p 8000:8080 --env-file .env meowsformer
```

See [`docs/deployment-fly.md`](./docs/deployment-fly.md) for Fly.io configuration (`fly.toml`) and deployment commands.

## Documentation

- [`docs/development-overview.md`](./docs/development-overview.md) — architecture summary and current status
- [`docs/technical-reference.md`](./docs/technical-reference.md) — module contracts, matcher scoring, WebSocket protocol
- [`docs/project-testing.md`](./docs/project-testing.md) — test suite layout and commands
- [`docs/deployment-fly.md`](./docs/deployment-fly.md) — Docker and Fly.io deployment guide
- [`docs/batch-reports/`](./docs/batch-reports/) — historical phase and sprint reports
