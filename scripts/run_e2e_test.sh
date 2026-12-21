#!/usr/bin/env bash
# Meowsformer E2E smoke test (Vue SPA + FastAPI WebSocket mainline)
# Supports Docker (container listens on PORT=8080, mapped to host :8000) or local Python (:8000).

set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Meowsformer E2E Smoke Test ==="

if [ ! -f .env ] || ! grep -q "OPENAI_API_KEY=sk-" .env; then
    echo "ERROR: Ensure .env exists with a valid OPENAI_API_KEY"
    exit 1
fi

HOST_PORT="${HOST_PORT:-8000}"
BASE_URL="http://localhost:${HOST_PORT}"
WS_URL="ws://localhost:${HOST_PORT}/ws/translate"
USING_DOCKER=false

cleanup() {
    if [ "$USING_DOCKER" = "true" ]; then
        docker rm -f meowsformer-test >/dev/null 2>&1 || true
    elif [ -n "${SERVER_PID:-}" ]; then
        kill "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if command -v docker >/dev/null 2>&1; then
    USING_DOCKER=true
    echo "Building and starting Docker container (host :${HOST_PORT} -> container :8080)..."
    docker build -t meowsformer:test .
    docker rm -f meowsformer-test >/dev/null 2>&1 || true
    docker run -d --name meowsformer-test -p "${HOST_PORT}:8080" --env-file .env meowsformer:test >/dev/null
else
    echo "Docker not available, starting local FastAPI server on :${HOST_PORT}..."
    uvicorn main:app --host 127.0.0.1 --port "${HOST_PORT}" &
    SERVER_PID=$!
fi

echo "Waiting for ${BASE_URL}/health ..."
for _ in $(seq 1 30); do
    if curl -fsS "${BASE_URL}/health" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

echo ""
echo "--- 1. Health Check GET /health ---"
HEALTH=$(curl -fsS "${BASE_URL}/health")
echo "$HEALTH"
echo "$HEALTH" | grep -q '"status":"ok"'

echo ""
echo "--- 2. Stats Endpoint GET /stats ---"
STATS=$(curl -fsS "${BASE_URL}/stats")
echo "$STATS"
echo "$STATS" | grep -q '"total_translate_calls"'

if [ "$USING_DOCKER" = "true" ]; then
    echo ""
    echo "--- 3. SPA History Fallback GET /about ---"
    ABOUT_CODE=$(curl -sS -o /dev/null -w "%{http_code}" "${BASE_URL}/about")
    echo "HTTP ${ABOUT_CODE}"
    [ "$ABOUT_CODE" = "200" ]
fi

echo ""
echo "--- 4. WebSocket Handshake & Control Flow (${WS_URL}) ---"
python3 - "$WS_URL" <<'PY'
import asyncio
import json
import sys
import websockets

async def main() -> None:
    uri = sys.argv[1]
    async with websockets.connect(uri, open_timeout=10) as ws:
        await ws.send(json.dumps({"type": "config", "breed_preference": "Maine Coon"}))
        # Send 1s of silent 16kHz 16-bit PCM then stop to validate full WS framing.
        await ws.send(b"\x00" * 32000)
        await ws.send(json.dumps({"type": "stop"}))
        seen_types = []
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=30)
            msg = json.loads(raw)
            seen_types.append(msg.get("type"))
            if msg.get("type") in {"result", "error"}:
                print("WS terminal message:", msg.get("type"), msg.get("detail", "ok"))
                break
        assert "transcription" in seen_types, f"Expected transcription message, got {seen_types}"

asyncio.run(main())
PY

echo ""
echo "=== E2E Smoke Test Passed ==="
