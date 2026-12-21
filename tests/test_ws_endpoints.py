"""
Focused, deterministic tests for app/api/ws_endpoints.py.

Uses ``asyncio.Event`` coordination rather than wall-clock sleeps.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from app.api.ws_endpoints import (
    MAX_CHUNK_BYTES,
    MAX_TEXT_MESSAGE_BYTES,
    StreamingSession,
    _handle_stop,
    _speculative_analysis,
    _word_count,
    ws_translate,
)
from app.schemas.ws_messages import (
    StreamingTranslationResult,
    TaggedSampleInfo,
    TargetTagSet,
)
from tests.shared_params import AUDIO_B64_STUB, BREED_DEFAULT, SAMPLE_ID_PRIMARY

_MOD = "app.api.ws_endpoints"
_5W = "hello world how are you"
_6W = "hello world how are you today"
_SHORT = "hi there"
_DIFF = "completely unrelated sentence about dogs and weather patterns"


def _tags(**kw: object) -> TargetTagSet:
    data: dict = dict(
        emotion=["lonely"],
        intent=["seeking_companionship"],
        acoustic=["prolonged"],
        social_context=["alone_at_home"],
        reasoning="test reasoning",
    )
    data.update(kw)
    return TargetTagSet(**data)


def _result() -> StreamingTranslationResult:
    return StreamingTranslationResult(
        transcription="",
        target_tags=_tags(),
        selected_sample=TaggedSampleInfo(
            sample_id=SAMPLE_ID_PRIMARY,
            breed=BREED_DEFAULT,
            context="Food",
            tags={"emotion": ["hungry"]},
            match_score=0.85,
            matched_tags={"emotion": ["hungry"]},
        ),
        audio_base64=AUDIO_B64_STUB,
        reasoning="test reasoning",
    )


class _ScriptedWS:
    """Deterministic WebSocket double backed by an asyncio.Queue."""

    def __init__(self, initial_messages: list[dict] | None = None) -> None:
        self._queue: asyncio.Queue[dict] = asyncio.Queue()
        for msg in initial_messages or []:
            self._queue.put_nowait(msg)
        self.sent: list[dict] = []
        self.sent_event = asyncio.Event()

    def push(self, msg: dict) -> None:
        self._queue.put_nowait(msg)

    async def accept(self) -> None:
        pass

    async def receive(self) -> dict:
        return await self._queue.get()

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)
        self.sent_event.set()


class TestWordCountCJK(unittest.TestCase):
    def test_english_cjk_mixed_and_punctuation(self) -> None:
        self.assertEqual(_word_count(""), 0)
        self.assertEqual(_word_count("   ，。！？  "), 0)
        self.assertEqual(_word_count("你好世界"), 4)
        self.assertEqual(_word_count("你好小猫咪"), 5)
        self.assertEqual(_word_count("你好 世界"), 4)
        self.assertEqual(_word_count("hello world how are you"), 5)
        self.assertEqual(_word_count("don't stop now"), 3)
        self.assertEqual(_word_count("我今天想吃cat food了"), 8)
        self.assertEqual(_word_count("こんにちは"), 5)
        self.assertEqual(_word_count("안녕하세요"), 5)


class TestWSValidationAndErrorHygiene(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_payloads_produce_sanitized_errors(self) -> None:
        ws = _ScriptedWS(
            [
                {"text": "not-json"},
                {"text": "[]"},
                {"text": json.dumps({"type": 123})},
                {"text": json.dumps({"type": "config", "breed_preference": ["bad"]})},
                {"text": json.dumps({"type": "unknown_cmd"})},
                {"text": "x" * (MAX_TEXT_MESSAGE_BYTES + 10)},
                {"bytes": b"\x00" * (MAX_CHUNK_BYTES + 1)},
                {"type": "websocket.disconnect", "code": 1000},
            ]
        )

        with patch(f"{_MOD}.load_tagged_samples"):
            await ws_translate(ws)

        errors = [m["detail"] for m in ws.sent if m.get("type") == "error"]
        self.assertEqual(len(errors), 7)
        self.assertIn("Invalid JSON", errors)
        self.assertIn("Message must be a JSON object", errors)
        self.assertIn("Invalid configuration message", errors)
        self.assertIn("Unsupported message type", errors)
        self.assertIn("Control message too large", errors)
        self.assertIn("Audio chunk exceeds maximum allowed size", errors)
        for detail in errors:
            self.assertNotIn("unknown_cmd", detail)

    async def test_internal_exception_is_not_leaked_to_client(self) -> None:
        session = StreamingSession()
        session.transcription.transcribe_final = AsyncMock(return_value=_5W)  # type: ignore[assignment]
        ws = _ScriptedWS()

        with (
            patch(f"{_MOD}.generate_target_tags", new_callable=AsyncMock, return_value=_tags()),
            patch(
                f"{_MOD}.select_and_encode",
                new_callable=AsyncMock,
                side_effect=RuntimeError("secret_internal_path=/etc/shadow"),
            ),
        ):
            await _handle_stop(ws, session)

        errors = [m["detail"] for m in ws.sent if m.get("type") == "error"]
        self.assertEqual(len(errors), 1)
        self.assertNotIn("secret_internal_path", errors[0])
        self.assertIn("Translation processing failed", errors[0])

    async def test_buffer_limit_notified_once(self) -> None:
        ts = MagicMock()
        ts.add_chunk = MagicMock(side_effect=[False, False])
        ts.should_transcribe = MagicMock(return_value=False)
        ts.reset = MagicMock()

        ws = _ScriptedWS(
            [
                {"bytes": b"\x00\x01"},
                {"bytes": b"\x00\x01"},
                {"type": "websocket.disconnect", "code": 1000},
            ]
        )

        with (
            patch(f"{_MOD}.load_tagged_samples"),
            patch(f"{_MOD}.StreamingTranscriptionSession", return_value=ts),
        ):
            await ws_translate(ws)

        errors = [m["detail"] for m in ws.sent if m.get("type") == "error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("Maximum recording length", errors[0])


class TestNonBlockingIntermediateAndCancellation(unittest.IsolatedAsyncioTestCase):
    async def test_intermediate_transcription_does_not_block_receive_loop(self) -> None:
        """While intermediate Whisper is blocked, subsequent chunks still get received."""
        intermediate_started = asyncio.Event()
        second_chunk_added = asyncio.Event()
        release_intermediate = asyncio.Event()
        intermediate_cancelled = asyncio.Event()

        chunks_received = 0

        def on_add_chunk(_data: bytes) -> bool:
            nonlocal chunks_received
            chunks_received += 1
            if chunks_received >= 2:
                second_chunk_added.set()
            return True

        async def slow_intermediate() -> str:
            intermediate_started.set()
            try:
                await release_intermediate.wait()
            except asyncio.CancelledError:
                intermediate_cancelled.set()
                raise
            return _5W

        ts = MagicMock()
        ts.add_chunk = MagicMock(side_effect=on_add_chunk)
        ts.should_transcribe = MagicMock(side_effect=[True, False])
        ts.transcribe_intermediate = AsyncMock(side_effect=slow_intermediate)
        ts.reset = MagicMock()

        ws = _ScriptedWS([{"bytes": b"\x00\x01"}])

        with (
            patch(f"{_MOD}.load_tagged_samples"),
            patch(f"{_MOD}.StreamingTranscriptionSession", return_value=ts),
        ):
            endpoint_task = asyncio.create_task(ws_translate(ws))
            await asyncio.wait_for(intermediate_started.wait(), timeout=2.0)

            # Deliver a second audio chunk while intermediate Whisper is still blocked
            ws.push({"bytes": b"\x02\x03"})
            await asyncio.wait_for(second_chunk_added.wait(), timeout=2.0)

            # Disconnecting must cancel the in-flight intermediate task cleanly
            ws.push({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(endpoint_task, timeout=2.0)

        self.assertEqual(chunks_received, 2)
        self.assertTrue(intermediate_cancelled.is_set())

    async def test_rolling_speculative_cancels_stale_task_and_sends_latest_preview(
        self,
    ) -> None:
        first_spec_started = asyncio.Event()
        first_spec_cancelled = asyncio.Event()
        second_spec_done = asyncio.Event()

        async def fake_gen(text: str) -> TargetTagSet:
            if text == _5W:
                first_spec_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    first_spec_cancelled.set()
                    raise
            tags = _tags(emotion=["hungry"], intent=["requesting_food"])
            second_spec_done.set()
            return tags

        ts = MagicMock()
        ts.add_chunk = MagicMock(return_value=True)
        ts.should_transcribe = MagicMock(side_effect=[True, True])
        ts.transcribe_intermediate = AsyncMock(side_effect=[_5W, _6W])
        ts.transcribe_final = AsyncMock(return_value=_6W)
        ts.latest_text = _6W
        ts.reset = MagicMock()

        ws = _ScriptedWS([{"bytes": b"\x00\x01"}])

        with (
            patch(f"{_MOD}.load_tagged_samples"),
            patch(f"{_MOD}.StreamingTranscriptionSession", return_value=ts),
            patch(f"{_MOD}.generate_target_tags", side_effect=fake_gen),
            patch(
                f"{_MOD}.select_and_encode",
                new_callable=AsyncMock,
                return_value=_result(),
            ),
        ):
            endpoint_task = asyncio.create_task(ws_translate(ws))
            await asyncio.wait_for(first_spec_started.wait(), timeout=2.0)

            ws.push({"bytes": b"\x02\x03"})
            await asyncio.wait_for(first_spec_cancelled.wait(), timeout=2.0)
            await asyncio.wait_for(second_spec_done.wait(), timeout=2.0)

            ws.push({"text": json.dumps({"type": "stop"})})
            ws.push({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(endpoint_task, timeout=2.0)

        self.assertTrue(first_spec_cancelled.is_set())
        previews = [m for m in ws.sent if m.get("type") == "analysis_preview"]
        self.assertEqual(len(previews), 1)
        self.assertEqual(previews[0]["emotion"], "hungry")

    async def test_short_text_does_not_fire_speculative_and_cancel_leaves_cache_empty(
        self,
    ) -> None:
        # < 5 words -> no speculative preview
        ts = MagicMock()
        ts.add_chunk = MagicMock(return_value=True)
        ts.should_transcribe = MagicMock(return_value=True)
        ts.transcribe_intermediate = AsyncMock(return_value=_SHORT)
        ts.transcribe_final = AsyncMock(return_value=_SHORT)
        ts.latest_text = _SHORT
        ts.reset = MagicMock()

        ws = _ScriptedWS(
            [
                {"bytes": b"\x00\x01"},
                {"text": json.dumps({"type": "stop"})},
                {"type": "websocket.disconnect", "code": 1000},
            ]
        )

        with (
            patch(f"{_MOD}.load_tagged_samples"),
            patch(f"{_MOD}.StreamingTranscriptionSession", return_value=ts),
            patch(f"{_MOD}.generate_target_tags", new_callable=AsyncMock, return_value=_tags()),
            patch(f"{_MOD}.select_and_encode", new_callable=AsyncMock, return_value=_result()),
        ):
            await asyncio.wait_for(ws_translate(ws), timeout=2.0)

        self.assertEqual(
            [m for m in ws.sent if m.get("type") == "analysis_preview"], []
        )

        # Direct _speculative_analysis cancellation emits no error and does not populate cache
        session = StreamingSession()
        ws2 = _ScriptedWS()
        entered = asyncio.Event()

        async def block_gen(_text: str) -> TargetTagSet:
            entered.set()
            await asyncio.Future()
            return _tags()

        with patch(f"{_MOD}.generate_target_tags", side_effect=block_gen):
            task = asyncio.create_task(_speculative_analysis(session, _5W, ws2))
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            task.cancel()
            await task

        self.assertEqual(ws2.sent, [])
        self.assertIsNone(session.speculative_cache.get())


class TestParallelStopAndSessionReset(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_stop_overlaps_final_and_speculative(self) -> None:
        final_started = asyncio.Event()
        spec_can_finish = asyncio.Event()

        async def gated_final() -> str:
            final_started.set()
            return _5W

        async def gated_spec() -> None:
            # Can only finish once transcribe_final has already started -> proves overlap
            await asyncio.wait_for(final_started.wait(), timeout=2.0)
            spec_can_finish.set()

        session = StreamingSession()
        session.transcription.transcribe_final = gated_final  # type: ignore[assignment]
        session._speculative_task = asyncio.create_task(gated_spec())
        session.speculative_cache.store(_5W, _tags())

        ws = _ScriptedWS()
        with (
            patch(f"{_MOD}.generate_target_tags", new_callable=AsyncMock) as mock_gen,
            patch(f"{_MOD}.select_and_encode", new_callable=AsyncMock, return_value=_result()),
        ):
            await asyncio.wait_for(_handle_stop(ws, session), timeout=2.0)

        self.assertTrue(spec_can_finish.is_set())
        mock_gen.assert_not_called()
        self.assertEqual(len([m for m in ws.sent if m.get("type") == "result"]), 1)

    async def test_cache_miss_calls_llm_and_timeout_cancels_speculative(self) -> None:
        session = StreamingSession()
        session.transcription.transcribe_final = AsyncMock(return_value=_DIFF)  # type: ignore[assignment]
        session.speculative_cache.store(_5W, _tags(emotion=["calm"]))

        spec_started = asyncio.Event()
        spec_cancelled = asyncio.Event()

        async def hung_spec() -> None:
            spec_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                spec_cancelled.set()
                raise

        session._speculative_task = asyncio.create_task(hung_spec())
        await asyncio.wait_for(spec_started.wait(), timeout=2.0)

        async def raise_timeout(aw, timeout=5.0):
            raise asyncio.TimeoutError()

        ws = _ScriptedWS()
        with (
            patch(f"{_MOD}.asyncio.wait_for", side_effect=raise_timeout),
            patch(
                f"{_MOD}.generate_target_tags",
                new_callable=AsyncMock,
                return_value=_tags(),
            ) as mock_gen,
            patch(f"{_MOD}.select_and_encode", new_callable=AsyncMock, return_value=_result()),
        ):
            await _handle_stop(ws, session)

        self.assertTrue(spec_cancelled.is_set())
        mock_gen.assert_awaited_once_with(_DIFF)
        self.assertEqual(len([m for m in ws.sent if m.get("type") == "result"]), 1)

    async def test_outer_cancellation_cancels_final_transcription_task(self) -> None:
        session = StreamingSession()
        final_started = asyncio.Event()
        final_cancelled = asyncio.Event()

        async def blocked_final() -> str:
            final_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                final_cancelled.set()
                raise
            return ""

        async def blocked_spec() -> None:
            await asyncio.Future()

        session.transcription.transcribe_final = blocked_final  # type: ignore[assignment]
        session._speculative_task = asyncio.create_task(blocked_spec())

        ws = _ScriptedWS()
        handle = asyncio.create_task(_handle_stop(ws, session))
        await asyncio.wait_for(final_started.wait(), timeout=2.0)
        handle.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await handle

        await asyncio.wait_for(final_cancelled.wait(), timeout=2.0)
        self.assertTrue(final_cancelled.is_set())
        await session.areset()

    async def test_final_transcription_failure_falls_back_to_latest_text(self) -> None:
        session = StreamingSession()
        session.transcription.transcribe_final = AsyncMock(  # type: ignore[assignment]
            side_effect=RuntimeError("Whisper unavailable")
        )
        session.transcription._latest_text = "fallback transcript"

        ws = _ScriptedWS()
        with (
            patch(f"{_MOD}.generate_target_tags", new_callable=AsyncMock, return_value=_tags()),
            patch(f"{_MOD}.select_and_encode", new_callable=AsyncMock, return_value=_result()),
        ):
            await _handle_stop(ws, session)

        finals = [
            m
            for m in ws.sent
            if m.get("type") == "transcription" and m.get("is_final") is True
        ]
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0]["text"], "fallback transcript")

    async def test_session_reset_between_utterances_and_config_update(self) -> None:
        """Stop resets buffer/cache while keeping breed_preference until reconfigured."""
        seen_breeds: list[str | None] = []

        async def capture_select(target_tags, breed_preference=None):
            seen_breeds.append(breed_preference)
            return _result()

        ts = MagicMock()
        ts.add_chunk = MagicMock(return_value=True)
        ts.should_transcribe = MagicMock(return_value=False)
        ts.transcribe_final = AsyncMock(side_effect=["first utterance", "second utterance"])
        ts.latest_text = ""
        ts.reset = MagicMock()

        ws = _ScriptedWS(
            [
                {"text": json.dumps({"type": "config", "breed_preference": BREED_DEFAULT})},
                {"bytes": b"\x00\x01"},
                {"text": json.dumps({"type": "stop"})},
                {"text": json.dumps({"type": "config", "breed_preference": None})},
                {"bytes": b"\x00\x01"},
                {"text": json.dumps({"type": "stop"})},
                {"type": "websocket.disconnect", "code": 1000},
            ]
        )

        with (
            patch(f"{_MOD}.load_tagged_samples"),
            patch(f"{_MOD}.StreamingTranscriptionSession", return_value=ts),
            patch(f"{_MOD}.generate_target_tags", new_callable=AsyncMock, return_value=_tags()),
            patch(f"{_MOD}.select_and_encode", side_effect=capture_select),
        ):
            await asyncio.wait_for(ws_translate(ws), timeout=2.0)

        self.assertEqual(seen_breeds, [BREED_DEFAULT, None])
        # Called after each stop + once in finally on disconnect
        self.assertGreaterEqual(ts.reset.call_count, 3)


if __name__ == "__main__":
    unittest.main()
