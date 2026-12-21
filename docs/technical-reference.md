# Technical reference

The source of truth for the current module layout and runtime contract is [`../README.md`](../README.md). The implementation is centered on `app/api/ws_endpoints.py`, `app/schemas/ws_messages.py`, the three services under `app/services/`, and the Vue composable `src/ui/src/composables/useStreamingTranslation.ts`.

Important constraints are enforced in code and tests. Audio frames are bounded to a 60-second, 16 kHz, 16-bit mono utterance. WebSocket control frames are validated and sanitized. Stop finalization runs final transcription in parallel with speculative work and reuses the cache only when the text is similar. Matching uses four weighted dimensions and clamps the optional breed boost to 1.0.

Run the commands and consult the verified counts in the README. Historical reports are not normative.
