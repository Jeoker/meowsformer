# Docker and Fly.io deployment

The deployment facts and caveats for the current mainline are maintained in [`../README.md`](../README.md). The image builds the Vue client into `static/ui` and runs FastAPI on `PORT=8080`.

```bash
docker build -t meowsformer .
docker run --rm -p 8000:8080 --env-file .env meowsformer
fly secrets set OPENAI_API_KEY=sk-...
fly deploy
```

Before deployment, check `/health`, `/`, `/about`, `/privacy`, and a real `WS /ws/translate` session. Keep the API key out of the image. The health check cannot verify OpenAI reachability, browser microphone permissions, or dataset availability. `FETCH_DATA=true` makes image builds depend on Zenodo availability.
