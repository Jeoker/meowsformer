"""
Meowsformer â€” WebSocket Streaming Endpoint
============================================
Real-time audio input â†’ non-blocking intermediate transcription â†’ rolling
speculative LLM target-tag generation â†’ sample matching â†’ playback.

Endpoint: ``ws://{host}/ws/translate``

Protocol (see ``app/schemas/ws_messages.py`` for full schema):

Client â†’ Server:
    - JSON ``{"type": "config", "breed_preference": "Maine Coon"}``
    - Binary frames â€” raw PCM 16-bit 16 kHz audio chunks
    - JSON ``{"type": "stop"}``

Server â†’ Client:
    - ``{"type": "transcription", "text": "...", "is_final": false}``
    - ``{"type": "analysis_preview", "emotion": "...", "intent": "..."}``
    - ``{"type": "result", ...}``
    - ``{"type": "error", "detail": "..."}``
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from loguru import logger
from pydantic import ValidationError

from app.request_stats import increment as increment_request_stat
from app.schemas.ws_messages import (
    WSAnalysisPreviewMessage,
    WSConfigMessage,
    WSErrorMessage,
    WSResultMessage,
    WSTranscriptionMessage,
)
from app.services.sample_matcher import load_tagged_samples
from app.services.sound_selection_service import (
    SpeculativeCache,
    generate_target_tags,
    select_and_encode,
)
from app.services.streaming_transcription_service import (
    StreamingTranscriptionSession,
)

router = APIRouter()

# â”€â”€ Protocol limits â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

MAX_CHUNK_BYTES = 262_144  # 256 KiB per binary frame
MAX_TEXT_MESSAGE_BYTES = 4_096  # 4 KiB per JSON control frame
MAX_BREED_PREFERENCE_LEN = 64
SPECULATIVE_MIN_WORDS = 5
SPECULATIVE_STOP_TIMEOUT = 5.0

_CJK_CHAR_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
)
_NON_CJK_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")


# â”€â”€ Session state â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class StreamingSession:
    """Per-connection session holding utterance state and background tasks."""

    def __init__(self) -> None:
        self.breed_preference: Optional[str] = None
        self.transcription = StreamingTranscriptionSession()
        self.speculative_cache = SpeculativeCache()
        self._intermediate_task: Optional[asyncio.Task] = None
        self._speculative_task: Optional[asyncio.Task] = None
        self._speculative_text: Optional[str] = None
        self._speculative_seq: int = 0
        self._generation: int = 0
        self._buffer_limit_notified: bool = False
        self._send_lock = asyncio.Lock()

    @property
    def generation(self) -> int:
        return self._generation

    def reset(self) -> None:
        """Synchronously clear utterance state and request cancellation of tasks."""
        self._generation += 1
        self.transcription.reset()
        self.speculative_cache.clear()
        self._buffer_limit_notified = False
        for task in (self._intermediate_task, self._speculative_task):
            if task and not task.done():
                task.cancel()
        self._intermediate_task = None
        self._speculative_task = None
        self._speculative_text = None
        self._speculative_seq += 1

    async def areset(self) -> None:
        """Clear utterance state and await cancellation of background tasks."""
        self._generation += 1
        tasks = [
            t
            for t in (self._intermediate_task, self._speculative_task)
            if t is not None
        ]
        self._intermediate_task = None
        self._speculative_task = None
        self._speculative_text = None
        self._speculative_seq += 1

        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

        self.transcription.reset()
        self.speculative_cache.clear()
        self._buffer_limit_notified = False


# â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def _word_count(text: str) -> int:
    """Count words across CJK and Latin/alphanumeric text without double-counting."""
    if not text:
        return 0
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    non_cjk = _CJK_CHAR_RE.sub(" ", text)
    latin_words = len(_NON_CJK_WORD_RE.findall(non_cjk))
    return cjk_count + latin_words


async def _send_json(
    websocket: WebSocket,
    payload: dict,
    session: Optional[StreamingSession] = None,
) -> None:
    """Serialize JSON sends on a WebSocket connection."""
    if session is None:
        await websocket.send_json(payload)
        return
    async with session._send_lock:
        await websocket.send_json(payload)


async def _cancel_task(task: Optional[asyncio.Task]) -> None:
    """Cancel an asyncio task and cleanly await its termination."""
    if task is None:
        return
    if not task.done():
        task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass


# â”€â”€ WebSocket endpoint â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


@router.websocket("/ws/translate")
async def ws_translate(websocket: WebSocket) -> None:
    """WebSocket endpoint for streaming cat-sound translation."""
    await websocket.accept()
    increment_request_stat("/ws/translate")
    logger.info("WebSocket connection accepted")

    # Ensure samples are loaded
    load_tagged_samples()

    session = StreamingSession()

    try:
        while True:
            message = await websocket.receive()

            # Client closed the tab / navigated away / reset â€” must exit; otherwise
            # Starlette raises: Cannot call "receive" once a disconnect message has been received.
            if message.get("type") == "websocket.disconnect":
                logger.info(
                    "WebSocket client disconnect (code={})",
                    message.get("code", ""),
                )
                break

            if message.get("text") is not None:
                raw_text = message["text"]
                if len(raw_text.encode("utf-8")) > MAX_TEXT_MESSAGE_BYTES:
                    await _send_error(websocket, "Control message too large", session)
                    continue

                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError:
                    await _send_error(websocket, "Invalid JSON", session)
                    continue

                if not isinstance(data, dict):
                    await _send_error(
                        websocket, "Message must be a JSON object", session
                    )
                    continue

                msg_type = data.get("type")
                if not isinstance(msg_type, str):
                    await _send_error(websocket, "Missing or invalid message type", session)
                    continue

                if msg_type == "config":
                    try:
                        cfg = WSConfigMessage.model_validate(data)
                    except ValidationError:
                        await _send_error(
                            websocket, "Invalid configuration message", session
                        )
                        continue
                    pref = (cfg.breed_preference or "").strip() or None
                    if pref and len(pref) > MAX_BREED_PREFERENCE_LEN:
                        await _send_error(
                            websocket, "Breed preference is too long", session
                        )
                        continue
                    # Reset any stale/abandoned utterance state before starting a new round
                    await session.areset()
                    session.breed_preference = pref
                    logger.info("Config: breed_preference={}", session.breed_preference)

                elif msg_type == "stop":
                    logger.info("Stop signal received â€” processing final result")
                    try:
                        await _handle_stop(websocket, session)
                    finally:
                        # Always reset utterance state for the next round (keep connection open)
                        await session.areset()

                else:
                    await _send_error(websocket, "Unsupported message type", session)

            elif message.get("bytes") is not None:
                audio_data = message["bytes"]
                if len(audio_data) > MAX_CHUNK_BYTES:
                    await _send_error(
                        websocket,
                        "Audio chunk exceeds maximum allowed size",
                        session,
                    )
                    continue

                accepted = session.transcription.add_chunk(audio_data)
                if not accepted and not session._buffer_limit_notified:
                    session._buffer_limit_notified = True
                    await _send_error(
                        websocket,
                        "Maximum recording length reached; stop recording to translate.",
                        session,
                        code="buffer_limit_reached",
                    )

                # Fire intermediate transcription asynchronously so receive() never blocks
                if (
                    session.transcription.should_transcribe()
                    and (
                        session._intermediate_task is None
                        or session._intermediate_task.done()
                    )
                ):
                    gen = session.generation
                    session._intermediate_task = asyncio.create_task(
                        _run_intermediate_transcription(session, websocket, gen)
                    )

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception:
        logger.exception("Unhandled WebSocket error")
        await _send_error(
            websocket, "An unexpected connection error occurred.", session
        )
    finally:
        await session.areset()


async def _run_intermediate_transcription(
    session: StreamingSession,
    websocket: WebSocket,
    generation: int,
) -> None:
    """Run intermediate Whisper transcription off the WebSocket receive loop."""
    try:
        text = await session.transcription.transcribe_intermediate()
        if not text or session.generation != generation:
            return

        await _send_json(
            websocket,
            WSTranscriptionMessage(text=text, is_final=False).model_dump(),
            session,
        )

        # Rolling speculative LLM â€” cancel stale, clear old cache, fire fresh
        if _word_count(text) >= SPECULATIVE_MIN_WORDS:
            if session._speculative_task and not session._speculative_task.done():
                session._speculative_task.cancel()
            session.speculative_cache.clear()
            session._speculative_seq += 1
            spec_seq = session._speculative_seq
            session._speculative_text = text
            logger.info("Firing speculative LLM (text: '{}'...)", text[:30])
            session._speculative_task = asyncio.create_task(
                _speculative_analysis(session, text, websocket, generation, spec_seq)
            )
    except asyncio.CancelledError:
        logger.debug("Intermediate transcription cancelled")
    except Exception as e:
        logger.error("Intermediate transcription task failed: {}", e)


async def _speculative_analysis(
    session: StreamingSession,
    text: str,
    websocket: WebSocket,
    generation: Optional[int] = None,
    speculative_seq: Optional[int] = None,
) -> None:
    """Run speculative LLM analysis on partial text without fallback poisoning."""
    try:
        tags = await generate_target_tags(text, allow_fallback=False)
        if generation is not None and session.generation != generation:
            return
        if speculative_seq is not None and session._speculative_seq != speculative_seq:
            return

        session.speculative_cache.store(text, tags)

        primary_emotion = tags.emotion[0] if tags.emotion else "unknown"
        primary_intent = tags.intent[0] if tags.intent else "unknown"

        await _send_json(
            websocket,
            WSAnalysisPreviewMessage(
                emotion=primary_emotion,
                intent=primary_intent,
            ).model_dump(),
            session,
        )
    except asyncio.CancelledError:
        logger.debug("Speculative analysis cancelled (superseded by newer text)")
    except Exception as e:
        logger.error("Speculative analysis failed (skipping cache/preview): {}", e)


async def _handle_stop(
    websocket: WebSocket,
    session: StreamingSession,
) -> None:
    """Handle stop: cancel intermediate â†’ finalize transcript â†’ reuse or cancel speculative â†’ result."""
    try:
        # Cancel any in-flight intermediate task before finalizing
        if session._intermediate_task is not None:
            await _cancel_task(session._intermediate_task)
            session._intermediate_task = None

        # Phase 1: finalize transcription first (any running speculative task continues in parallel)
        try:
            final_text = await session.transcription.transcribe_final()
        except asyncio.CancelledError:
            await _cancel_task(session._speculative_task)
            raise
        except Exception as e:
            logger.warning(
                "Final transcription task failed, using latest intermediate: {}", e
            )
            final_text = session.transcription.latest_text

        await _send_json(
            websocket,
            WSTranscriptionMessage(text=final_text, is_final=True).model_dump(),
            session,
        )

        if not final_text:
            await _cancel_task(session._speculative_task)
            await _send_error(websocket, "No speech detected", session)
            return

        # Phase 2: only await an in-flight speculative task if its text can hit the cache;
        # otherwise cancel immediately instead of waiting up to SPECULATIVE_STOP_TIMEOUT.
        if session._speculative_task and not session._speculative_task.done():
            if SpeculativeCache.texts_similar(session._speculative_text, final_text):
                try:
                    await asyncio.wait_for(
                        session._speculative_task,
                        timeout=SPECULATIVE_STOP_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.warning("Speculative task timed out")
                    await _cancel_task(session._speculative_task)
                except asyncio.CancelledError:
                    await _cancel_task(session._speculative_task)
                    raise
            else:
                logger.info(
                    "Final text diverges from in-flight speculative text â€” cancelling speculative task"
                )
                await _cancel_task(session._speculative_task)

        # Phase 3: decide tag source (bind cache reuse strictly to current speculative text)
        if (
            session._speculative_text is not None
            and session.speculative_cache.cached_text == session._speculative_text
            and session.speculative_cache.is_similar(final_text)
        ):
            logger.info("Reusing cached LLM result (text similar)")
            target_tags = session.speculative_cache.get()
        else:
            logger.info("Final text differs or cache empty â€” calling LLM")
            target_tags = await generate_target_tags(final_text)

        if target_tags is None:
            await _send_error(websocket, "Failed to generate target tags", session)
            return

        # Phase 4: match + encode + send
        result = await select_and_encode(
            target_tags=target_tags,
            breed_preference=session.breed_preference,
        )

        if result is None:
            await _send_error(websocket, "No matching cat sound found", session)
            return

        result.transcription = final_text

        await _send_json(
            websocket,
            WSResultMessage(
                transcription=final_text,
                selected_category=result.selected_sample,
                audio_base64=result.audio_base64,
                reasoning=result.reasoning,
            ).model_dump(),
            session,
        )

        logger.success(
            "Result sent: sample={}, score={:.3f}",
            result.selected_sample.sample_id,
            result.selected_sample.match_score,
        )

    except asyncio.CancelledError:
        await _cancel_task(session._speculative_task)
        raise
    except Exception:
        logger.exception("Error in stop handler")
        await _send_error(
            websocket,
            "Translation processing failed. Please try again.",
            session,
        )


async def _send_error(
    websocket: WebSocket,
    detail: str,
    session: Optional[StreamingSession] = None,
    code: Optional[str] = None,
) -> None:
    """Send a sanitized error message to the client."""
    try:
        payload = WSErrorMessage(detail=detail, code=code).model_dump(exclude_none=True)
        await _send_json(websocket, payload, session)
    except Exception:
        pass
