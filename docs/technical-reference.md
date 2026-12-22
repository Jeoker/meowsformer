# Technical reference

This reference describes the current Vue 3 and FastAPI WebSocket mainline. The top-level [`README.md`](../README.md) is the source of truth for setup, status, risks, and verified counts.

## WebSocket contract

`WS /ws/translate` accepts JSON `config` and `stop` control messages plus binary 16 kHz, 16-bit mono PCM frames. Text control frames are limited to 4,096 bytes and binary frames to 256 KiB. Invalid payloads receive sanitized errors. The bounded utterance is 60 seconds, or 1,920,000 PCM bytes. Reaching that bound emits `buffer_limit_reached`, then the client stops capture and sends `stop`.

Intermediate transcription runs asynchronously. Speculative target tags start after at least five words. On `stop`, final transcription and speculative work run in parallel. Cache reuse requires similar speculative text and is bounded by a five-second wait. The `result` payload contains `selected_category`, `transcription`, `audio_base64`, and `reasoning`; it does not include target-tag dimensions. Selection tries at most five picks and drops each picked sample that has no local WAV file. If none of them has one, the endpoint returns `No matching cat sound found`.

## Matching and configuration

The scored dimensions use weights `1/3`, `1/3`, `1/6`, and `1/6` for `emotion`, `intent`, `acoustic`, and `social_context`. `breed_voice` remains catalog metadata. A matching client `breed_preference` adds `0.05`, clamped to `1.0`. Samples within `0.04` of the best score are candidates. Samples among the last four returned on the same connection are skipped while another candidate remains; if every candidate was returned recently, the least recently returned one is used. Otherwise each cat contributes its best-scoring candidate, and one of those is chosen at random.

Each dimension scores the share of target tags that the sample carries, `|target ∩ sample| / |target|`, so extra tags on a sample cost nothing. Target tags that no loaded sample carries are dropped before scoring, and the language-model prompt lists only tags that occur in the loaded index. The one-per-cat rule reads cat identity from the record's `cat_id`. Records without `cat_id` fall back to the second `_` segment of the sample id; this parsing is temporary and stays until a library reading module, which does not exist yet, supplies cat identity.

Because of the random pick, the same input can return different sounds; the owner has confirmed this behaviour. The About page and the How it works panel describe it, so a change to the selection must update that text in the same change. A larger matching redesign and a merged multi-dataset library are planned but not implemented; this reference describes only the current code.

`DEBUG_MODE`, `LLM_MODEL`, `WHISPER_LANGUAGE`, `CORS_ALLOW_ORIGINS`, `LOG_FILE`, and `STATS_FILE` are configured through Pydantic settings. The returned sample is the stored WAV file's bytes, base64-encoded without decoding. `soundfile` only wraps the microphone PCM in an in-memory WAV for Whisper transcription; it needs Linux `libsndfile1` in the container.

## Sample index

`tools/download_datasets.py` writes `assets/audio_db/registry.json`, and `tools/build_tags.py` writes `tagged_samples.json` from it. Both hold 470 CatMeows samples: the 440 meows of the published dataset and 30 uncut sequences of close vocalisations from `sequences/` in the extras archive, which are kept on purpose. The 13 recordings under `other_vocalizations/`, which the dataset authors excluded as sounds other than meows, are not indexed. Whether a clip is a cat call is a property of the data, so the index generator decides it and the matcher scores whatever the index contains.

Every `tagged_samples.json` record carries `cat_id` as `<dataset>:<registry cat_id>`, for example `catmeows:ANI01`, so ids from different datasets cannot collide. `dataset_cat_id` in `tools/build_tags.py` is the only definition of that format, and it stops the build when a registry record has no `dataset` or `cat_id`. In the registry, `cat_name` holds the cat owner's id, the `OOOOO` field of the CatMeows file names, not the cat's name; the owner id `SIM01` covers ten cats. The field keeps its name.

The download also fetches the Meowsic Zenodo record `10.5281/zenodo.3245999`. That record contains only a conference paper PDF and no audio, so the registry lists `meowsic` with zero samples.

## SPA fallback

The backend serves a static file only when `static/ui/index.html` exists. Existing static paths are returned directly. `/`, `/about`, and `/privacy` fall back to `index.html`. Missing API, WebSocket, asset, or path-traversal targets return 404.
