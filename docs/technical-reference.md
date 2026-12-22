# Technical reference

This reference describes the current Vue 3 and FastAPI WebSocket mainline. The top-level [`README.md`](../README.md) is the source of truth for setup, status, risks, and verified counts.

## WebSocket contract

`WS /ws/translate` accepts JSON `config` and `stop` control messages plus binary 16 kHz, 16-bit mono PCM frames. Text control frames are limited to 4,096 bytes and binary frames to 256 KiB. Invalid payloads receive sanitized errors. The bounded utterance is 60 seconds, or 1,920,000 PCM bytes. Reaching that bound emits `buffer_limit_reached`, then the client stops capture and sends `stop`.

Intermediate transcription runs asynchronously. Speculative target tags start after at least five words. On `stop`, final transcription and speculative work run in parallel. Cache reuse requires similar speculative text and is bounded by a five-second wait. The `result` payload contains `selected_category`, `transcription`, `audio_base64`, and `reasoning`; it does not include target-tag dimensions. Selection tries at most five picks and drops each picked sample that has no local WAV file. If none of them has one, the endpoint returns `No matching cat sound found`.

## Matching and configuration

The scored dimensions use weights `1/3`, `1/3`, `1/6`, and `1/6` for `emotion`, `intent`, `acoustic`, and `social_context`. `breed_voice` remains catalog metadata. A matching client `breed_preference` adds `0.05`, clamped to `1.0`. Samples within `0.04` of the best score are candidates. Samples among the last four returned on the same connection are skipped while another candidate remains; if every candidate was returned recently, the least recently returned one is used. Otherwise each cat contributes its best-scoring candidate, and one of those is chosen at random.

`DEBUG_MODE`, `LLM_MODEL`, `WHISPER_LANGUAGE`, `CORS_ALLOW_ORIGINS`, `LOG_FILE`, and `STATS_FILE` are configured through Pydantic settings. Runtime audio is encoded in memory with `soundfile` and needs Linux `libsndfile1` in the container.

## SPA fallback

The backend serves a static file only when `static/ui/index.html` exists. Existing static paths are returned directly. `/`, `/about`, and `/privacy` fall back to `index.html`. Missing API, WebSocket, asset, or path-traversal targets return 404.
