"""
Meowsformer — Streaming Transcription Service
===============================================
Accumulates bounded PCM audio chunks and periodically sends in-memory WAV
buffers to the OpenAI Whisper API for transcription.

Design:
- Audio chunks arrive ~256ms apart over WebSocket (16 kHz, 16-bit mono PCM).
- Total buffered PCM is strictly bounded (default 60s) and odd-byte safe.
- Intermediate transcriptions run at most every ``MIN_TRANSCRIPTION_INTERVAL``
  seconds, with exponential backoff on Whisper errors.
- On ``stop``, one final Whisper call produces the definitive text, unless the
  buffer is shorter than ``MIN_FINAL_BUFFER_SIZE``.
"""

from __future__ import annotations

import asyncio
import io
import time
from typing import TYPE_CHECKING, Optional

import numpy as np
import soundfile as sf
from loguru import logger

from app.core.api_client import get_async_openai_client
from app.core.config import settings

if TYPE_CHECKING:
    from openai import AsyncOpenAI

# Lazy-initialized async OpenAI client
_client: Optional["AsyncOpenAI"] = None


def _get_client() -> "AsyncOpenAI":
    global _client
    if _client is None:
        _client = get_async_openai_client()
    return _client


class StreamingTranscriptionSession:
    """Manages bounded PCM audio buffer and incremental Whisper transcription."""

    # Minimum interval between successful intermediate transcription calls (seconds)
    MIN_TRANSCRIPTION_INTERVAL = 2.5
    # Exponential backoff bounds after intermediate Whisper errors (seconds)
    ERROR_BACKOFF_BASE = 5.0
    ERROR_BACKOFF_MAX = 30.0
    # Minimum new audio before each intermediate transcription (~1s of 16kHz 16-bit mono)
    MIN_BUFFER_SIZE = 16000 * 2 * 1
    # Below ~0.3s the final buffer cannot hold speech, so stop skips Whisper
    MIN_FINAL_BUFFER_SIZE = 16000 * 2 * 3 // 10
    # Maximum buffered recording duration (~60s of 16kHz 16-bit mono = 1,920,000 bytes)
    MAX_DURATION_SECONDS = 60
    MAX_BUFFER_BYTES = 16000 * 2 * MAX_DURATION_SECONDS

    def __init__(
        self,
        sample_rate: int = 16000,
        max_buffer_bytes: Optional[int] = None,
    ) -> None:
        self.sample_rate = sample_rate
        default_max = sample_rate * 2 * self.MAX_DURATION_SECONDS
        chosen_max = default_max if max_buffer_bytes is None else max(2, max_buffer_bytes)
        # Keep max_buffer_bytes even so 16-bit PCM frames stay aligned
        self.max_buffer_bytes = chosen_max - (chosen_max % 2)

        self._chunks: list[bytes] = []
        self._total_bytes = 0
        self._transcribed_bytes = 0
        self._last_chunk_added_audio = False
        self._last_transcription_time = 0.0
        self._next_allowed_time = 0.0
        self._consecutive_failures = 0
        self._in_flight = False
        self._truncated = False
        self._latest_text = ""

    @property
    def buffer_size(self) -> int:
        return self._total_bytes

    @property
    def latest_text(self) -> str:
        return self._latest_text

    @property
    def is_buffer_full(self) -> bool:
        return self._total_bytes >= self.max_buffer_bytes

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def add_chunk(self, data: bytes) -> bool:
        """Append an audio chunk up to ``max_buffer_bytes``.

        Returns ``True`` if the entire chunk fit in the buffer, or ``False``
        if the buffer reached its cap (truncating or dropping excess bytes).
        """
        self._last_chunk_added_audio = False
        if not data:
            return True

        remaining = self.max_buffer_bytes - self._total_bytes
        if remaining <= 0:
            self._truncated = True
            return False

        self._last_chunk_added_audio = True
        if len(data) > remaining:
            self._chunks.append(data[:remaining])
            self._total_bytes += remaining
            self._truncated = True
            return False

        self._chunks.append(data)
        self._total_bytes += len(data)
        return True

    def should_transcribe(self) -> bool:
        """Check whether an intermediate transcription should be fired now."""
        if not self._last_chunk_added_audio:
            return False
        if self._total_bytes - self._transcribed_bytes < self.MIN_BUFFER_SIZE:
            return False
        if self._in_flight:
            return False
        return time.monotonic() >= self._next_allowed_time

    async def transcribe_intermediate(self) -> Optional[str]:
        """Transcribe the accumulated buffer (intermediate call).

        Applies exponential backoff on Whisper API errors so failing upstream
        requests do not hammer the API on every incoming audio chunk.
        """
        if not self._chunks or self._in_flight:
            return None

        self._in_flight = True
        snapshot_bytes = self._total_bytes
        try:
            text = await self._call_whisper()
            now = time.monotonic()
            self._transcribed_bytes = snapshot_bytes
            self._latest_text = text
            self._last_transcription_time = now
            self._consecutive_failures = 0
            self._next_allowed_time = now + self.MIN_TRANSCRIPTION_INTERVAL
            return text
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._consecutive_failures += 1
            backoff = min(
                self.ERROR_BACKOFF_BASE * (2 ** (self._consecutive_failures - 1)),
                self.ERROR_BACKOFF_MAX,
            )
            now = time.monotonic()
            self._last_transcription_time = now
            self._next_allowed_time = now + backoff
            logger.error(
                "Intermediate transcription failed (attempt {}, backing off {:.1f}s): {}",
                self._consecutive_failures,
                backoff,
                type(e).__name__,
            )
            return None
        finally:
            self._in_flight = False

    async def transcribe_final(self) -> str:
        """Transcribe the complete buffer (final call after user stops)."""
        if self._total_bytes < self.MIN_FINAL_BUFFER_SIZE:
            return ""

        try:
            text = await self._call_whisper()
            self._latest_text = text
            return text
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("Final transcription failed: {}", type(e).__name__)
            return self._latest_text

    def _pcm_to_wav_bytes(self, pcm_bytes: bytes) -> bytes:
        """Encode raw 16-bit PCM bytes into an in-memory WAV payload.

        Drops a trailing odd byte safely so ``np.frombuffer(..., np.int16)``
        never raises ``ValueError``.
        """
        usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable_len <= 0:
            return b""

        audio_array = (
            np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).astype(np.float32)
            / 32768.0
        )

        buf = io.BytesIO()
        sf.write(buf, audio_array, self.sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    async def _call_whisper(self) -> str:
        """Send an in-memory WAV snapshot of the buffer to the Whisper API."""
        combined = b"".join(self._chunks)
        wav_bytes = self._pcm_to_wav_bytes(combined)
        if not wav_bytes:
            return ""

        wav_file = io.BytesIO(wav_bytes)
        wav_file.name = "audio.wav"

        client = _get_client()
        kw: dict = {
            "model": "whisper-1",
            "file": wav_file,
            "response_format": "text",
        }
        lang = (settings.WHISPER_LANGUAGE or "").strip()
        if lang:
            kw["language"] = lang
        transcription = await client.audio.transcriptions.create(**kw)

        return (
            transcription.strip()
            if isinstance(transcription, str)
            else str(transcription).strip()
        )

    def get_buffer_as_wav_bytes(self) -> bytes:
        """Return the buffered PCM audio encoded as in-memory WAV bytes."""
        combined = b"".join(self._chunks)
        return self._pcm_to_wav_bytes(combined)

    def reset(self) -> None:
        """Clear the audio buffer and transcription/backoff state."""
        self._chunks.clear()
        self._total_bytes = 0
        self._transcribed_bytes = 0
        self._last_chunk_added_audio = False
        self._last_transcription_time = 0.0
        self._next_allowed_time = 0.0
        self._consecutive_failures = 0
        self._in_flight = False
        self._truncated = False
        self._latest_text = ""
