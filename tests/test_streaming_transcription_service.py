"""
Focused tests for app/services/streaming_transcription_service.py.
"""

from __future__ import annotations

import io
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import app.services.streaming_transcription_service as sts
from app.services.streaming_transcription_service import StreamingTranscriptionSession
from tests.shared_params import DUMMY_PCM_BYTES


class TestBoundedPCMAndOddBytes(unittest.TestCase):
    def test_buffer_enforces_hard_cap(self) -> None:
        session = StreamingTranscriptionSession(sample_rate=16000, max_buffer_bytes=100)
        self.assertTrue(session.add_chunk(b"\x01\x02" * 30))  # 60 bytes
        self.assertEqual(session.buffer_size, 60)
        self.assertFalse(session.is_buffer_full)

        # Next 60 bytes exceed cap of 100 -> truncated cleanly to 100 and returns False
        self.assertFalse(session.add_chunk(b"\x03\x04" * 30))
        self.assertEqual(session.buffer_size, 100)
        self.assertTrue(session.is_buffer_full)

        # Further writes stay capped
        self.assertFalse(session.add_chunk(b"\x05\x06" * 10))
        self.assertEqual(session.buffer_size, 100)

    def test_odd_byte_chunks_encode_safely_without_value_error(self) -> None:
        session = StreamingTranscriptionSession(sample_rate=16000)
        session.add_chunk(b"\x01")  # 1 byte -> no full 16-bit frame yet
        self.assertEqual(session.get_buffer_as_wav_bytes(), b"")

        session.add_chunk(b"\x02\x03\x04\x05")  # total 5 bytes -> 4 usable bytes
        wav_bytes = session.get_buffer_as_wav_bytes()
        self.assertTrue(wav_bytes.startswith(b"RIFF"))
        self.assertIn(b"WAVE", wav_bytes[:16])


class TestInMemoryWhisperAndLanguage(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        sts._client = None

    def tearDown(self) -> None:
        sts._client = None

    async def test_call_whisper_sends_in_memory_wav_bytesio(self) -> None:
        session = StreamingTranscriptionSession(sample_rate=16000)
        session.add_chunk(DUMMY_PCM_BYTES + b"\x7f")  # odd byte length

        mock_client = MagicMock()
        mock_create = AsyncMock(return_value="  dinner time  ")
        mock_client.audio.transcriptions.create = mock_create

        with (
            patch.object(sts, "_get_client", return_value=mock_client),
            patch.object(sts, "settings") as mock_settings,
        ):
            mock_settings.WHISPER_LANGUAGE = "en"
            text = await session._call_whisper()

        self.assertEqual(text, "dinner time")
        kwargs = mock_create.call_args.kwargs
        self.assertEqual(kwargs["model"], "whisper-1")
        self.assertEqual(kwargs["response_format"], "text")
        self.assertEqual(kwargs["language"], "en")
        self.assertIsInstance(kwargs["file"], io.BytesIO)
        self.assertEqual(kwargs["file"].name, "audio.wav")
        self.assertTrue(kwargs["file"].getvalue().startswith(b"RIFF"))

    async def test_empty_or_single_byte_buffer_skips_whisper(self) -> None:
        session = StreamingTranscriptionSession(sample_rate=16000)
        session.add_chunk(b"\x01")
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value="ignored")

        with patch.object(sts, "_get_client", return_value=mock_client):
            text = await session._call_whisper()

        self.assertEqual(text, "")
        mock_client.audio.transcriptions.create.assert_not_awaited()


class TestWhisperErrorBackoff(unittest.IsolatedAsyncioTestCase):
    async def test_exponential_backoff_on_failures_and_reset_on_success(self) -> None:
        session = StreamingTranscriptionSession(sample_rate=16000)
        session.add_chunk(b"\x00\x00" * 16000)  # >= MIN_BUFFER_SIZE (1s)

        now = 100.0
        with (
            patch.object(sts.time, "monotonic", side_effect=lambda: now),
            patch.object(
                session,
                "_call_whisper",
                new_callable=AsyncMock,
                side_effect=RuntimeError("429 rate limit"),
            ),
        ):
            self.assertTrue(session.should_transcribe())

            # Failure 1 -> 5.0s backoff
            self.assertIsNone(await session.transcribe_intermediate())
            self.assertEqual(session.consecutive_failures, 1)
            self.assertFalse(session.should_transcribe())

            now = 104.9
            self.assertFalse(session.should_transcribe())
            now = 105.0
            self.assertTrue(session.should_transcribe())

            # Failure 2 -> 10.0s backoff
            self.assertIsNone(await session.transcribe_intermediate())
            self.assertEqual(session.consecutive_failures, 2)
            now = 114.9
            self.assertFalse(session.should_transcribe())
            now = 115.0
            self.assertTrue(session.should_transcribe())

        # Recovery resets failure count and restores normal 2.5s interval
        with (
            patch.object(sts.time, "monotonic", side_effect=lambda: now),
            patch.object(
                session,
                "_call_whisper",
                new_callable=AsyncMock,
                return_value="recovered text",
            ),
        ):
            self.assertEqual(await session.transcribe_intermediate(), "recovered text")
            self.assertEqual(session.consecutive_failures, 0)
            self.assertEqual(session.latest_text, "recovered text")
            session.add_chunk(b"\x00\x00" * 16000)
            now = 117.4
            self.assertFalse(session.should_transcribe())
            now = 117.5
            self.assertTrue(session.should_transcribe())

    async def test_final_falls_back_to_latest_text_and_reset_clears_state(self) -> None:
        session = StreamingTranscriptionSession(sample_rate=16000)
        session.add_chunk(b"\x00" * session.MIN_FINAL_BUFFER_SIZE)
        session._latest_text = "cached intermediate"

        with patch.object(
            session,
            "_call_whisper",
            new_callable=AsyncMock,
            side_effect=RuntimeError("network error"),
        ):
            self.assertEqual(await session.transcribe_final(), "cached intermediate")

        session.reset()
        self.assertEqual(session.buffer_size, 0)
        self.assertEqual(session.latest_text, "")
        self.assertEqual(session.consecutive_failures, 0)


class TestNoWhisperWithoutNewAudio(unittest.IsolatedAsyncioTestCase):
    async def _drive(
        self, session: StreamingTranscriptionSession, frames: list[tuple[float, bytes]]
    ) -> list[int]:
        """Feed (time, bytes) frames like the endpoint does; return buffer sizes sent to Whisper."""
        now = 0.0
        sent: list[int] = []

        async def fake_whisper() -> str:
            sent.append(session.buffer_size)
            return "words"

        with (
            patch.object(sts.time, "monotonic", side_effect=lambda: now),
            patch.object(session, "_call_whisper", side_effect=fake_whisper),
        ):
            for now, data in frames:
                session.add_chunk(data)
                if session.should_transcribe():
                    await session.transcribe_intermediate()
        return sent

    async def test_full_buffer_then_small_frames_for_an_hour(self) -> None:
        session = StreamingTranscriptionSession(sample_rate=16000)
        fill = [(i * 1.0, b"\x00" * 262_144) for i in range(8)]
        trickle = [(8.0 + i * 0.5, b"\x00\x00") for i in range(7200)]
        sent = await self._drive(session, fill + trickle)

        self.assertTrue(session.is_buffer_full)
        self.assertTrue(all(n < session.max_buffer_bytes for n in sent))
        self.assertLessEqual(len(sent), 8)

    async def test_trickle_is_bounded_by_buffered_audio_not_elapsed_time(self) -> None:
        session = StreamingTranscriptionSession(sample_rate=16000)
        head = [(0.0, b"\x00" * session.MIN_BUFFER_SIZE)]
        trickle = [(i * 2.6, b"\x00\x00") for i in range(1, 1385)]
        sent = await self._drive(session, head + trickle)

        self.assertEqual(len(sent), session.buffer_size // session.MIN_BUFFER_SIZE)

    async def test_final_skips_whisper_below_minimum_and_calls_it_at_minimum(self) -> None:
        for size, expected_calls, expected_text in (
            (2, 0, ""),
            (StreamingTranscriptionSession.MIN_FINAL_BUFFER_SIZE - 2, 0, ""),
            (StreamingTranscriptionSession.MIN_FINAL_BUFFER_SIZE, 1, "meow"),
        ):
            session = StreamingTranscriptionSession(sample_rate=16000)
            session.add_chunk(b"\x00" * size)
            with patch.object(
                session, "_call_whisper", new_callable=AsyncMock, return_value="meow"
            ) as whisper:
                self.assertEqual(await session.transcribe_final(), expected_text)
            self.assertEqual(whisper.await_count, expected_calls, size)


if __name__ == "__main__":
    unittest.main()
