# Development overview

The supported mainline is documented in [`../README.md`](../README.md). It is a Vue 3 SPA backed by FastAPI `WS /ws/translate`, with `/health`, `/stats`, and static SPA history fallback routes. Legacy Flet, REST translation, DSP/PSOLA, ChromaDB, and RAG paths are removed and are not supported.

Use the README for architecture, setup, run commands, verification counts, deployment caveats, and current risks. Historical phase reports under `batch-reports/` are reference material only.
