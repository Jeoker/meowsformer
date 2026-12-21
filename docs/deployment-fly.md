# Docker and Fly.io deployment

The multi-stage [`Dockerfile`](../Dockerfile) builds the Vue client into `static/ui` and runs FastAPI on `PORT=8080`. The runtime image needs `libsndfile1`. `FETCH_DATA` defaults to `false`, and `.dockerignore` excludes raw audio, so `/ws/translate` cannot produce a matching sound unless the image includes WAV files.

```bash
docker build --build-arg FETCH_DATA=true -t meowsformer .
docker run --rm -p 8000:8080 --env-file .env meowsformer
fly secrets set OPENAI_API_KEY=sk-...
fly deploy
```

`fly.toml` sets `FETCH_DATA=true`, `internal_port=8080`, and `/health` as the machine check. Pushes to `main` trigger `.github/workflows/fly-deploy.yml`. Before deployment, verify `/health`, `/`, `/about`, `/privacy`, and a real `WS /ws/translate` session. Health checks do not prove OpenAI reachability, browser microphone permissions, authentication, rate limiting, or dataset availability.
