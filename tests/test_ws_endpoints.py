"""
Focused, deterministic tests for app/api/ws_endpoints.py.

Uses ``asyncio.Event`` coordination rather than wall-clock sleeps.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from loguru import logger

from app.api.ws_endpoints import (
    MAX_CHUNK_BYTES,
    MAX_TEXT_MESSAGE_BYTES,
    StreamingSession,
    _handle_stop,
    _run_intermediate_transcription,
    _speculative_analysis,
    _word_count,
    ws_translate,
)
from app.schemas.ws_messages import (
    StreamingTranslationResult,
    TaggedSampleInfo,
    TargetTagSet,
)
import app.services.streaming_transcription_service as sts
from app.services.sample_matcher import TaggedSample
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

    async def test_buffer_limit_notified_once_with_code_and_reset_on_config(self) -> None:
        """Buffer limit sends code='buffer_limit_reached'; config resets full buffer for next round."""
        from app.services.streaming_transcription_service import (
            StreamingTranscriptionSession,
        )

        # Tiny 4-byte cap so 2 chunks fill and exceed the buffer deterministically
        real_ts = StreamingTranscriptionSession(sample_rate=16000, max_buffer_bytes=4)
        real_ts.should_transcribe = MagicMock(return_value=False)  # type: ignore[method-assign]
        real_ts.transcribe_final = AsyncMock(return_value="second round speech")  # type: ignore[method-assign]

        ws = _ScriptedWS(
            [
                {"bytes": b"\x00\x01\x02\x03"},  # fills 4-byte cap
                {"bytes": b"\x04\x05"},  # exceeds cap -> notifies once
                {"bytes": b"\x06\x07"},  # still capped -> no duplicate notification
                # Abandon round without stop and start a fresh round via config
                {"text": json.dumps({"type": "config", "breed_preference": BREED_DEFAULT})},
                {"bytes": b"\x08\x09"},  # must be accepted into fresh buffer
                {"text": json.dumps({"type": "stop"})},
                {"type": "websocket.disconnect", "code": 1000},
            ]
        )

        captured_sizes: list[int] = []
        orig_final = real_ts.transcribe_final

        async def record_size_and_final() -> str:
            captured_sizes.append(real_ts.buffer_size)
            return await orig_final()

        real_ts.transcribe_final = record_size_and_final  # type: ignore[method-assign]

        with (
            patch(f"{_MOD}.load_tagged_samples"),
            patch(f"{_MOD}.StreamingTranscriptionSession", return_value=real_ts),
            patch(f"{_MOD}.generate_target_tags", new_callable=AsyncMock, return_value=_tags()),
            patch(f"{_MOD}.select_and_encode", new_callable=AsyncMock, return_value=_result()),
        ):
            await asyncio.wait_for(ws_translate(ws), timeout=2.0)

        errors = [m for m in ws.sent if m.get("type") == "error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].get("code"), "buffer_limit_reached")
        self.assertIn("Maximum recording length", errors[0]["detail"])
        # Second round received only the 2 new bytes (stale 4-byte full buffer was cleared)
        self.assertEqual(captured_sizes, [2])
        self.assertEqual(len([m for m in ws.sent if m.get("type") == "result"]), 1)

    async def test_buffer_limit_then_stop_translates_bounded_utterance(self) -> None:
        from app.services.streaming_transcription_service import (
            StreamingTranscriptionSession,
        )

        real_ts = StreamingTranscriptionSession(sample_rate=16000, max_buffer_bytes=4)
        real_ts.should_transcribe = MagicMock(return_value=False)  # type: ignore[method-assign]
        real_ts.transcribe_final = AsyncMock(return_value="bounded sixty second speech")  # type: ignore[method-assign]

        ws = _ScriptedWS(
            [
                {"bytes": b"\x00\x01\x02\x03\x04\x05"},  # hits 4-byte cap immediately
                {"text": json.dumps({"type": "stop"})},
                {"bytes": b"\x0a\x0b"},  # next round accepts fresh chunks
                {"type": "websocket.disconnect", "code": 1000},
            ]
        )

        with (
            patch(f"{_MOD}.load_tagged_samples"),
            patch(f"{_MOD}.StreamingTranscriptionSession", return_value=real_ts),
            patch(f"{_MOD}.generate_target_tags", new_callable=AsyncMock, return_value=_tags()),
            patch(f"{_MOD}.select_and_encode", new_callable=AsyncMock, return_value=_result()),
        ):
            await asyncio.wait_for(ws_translate(ws), timeout=2.0)

        errors = [m for m in ws.sent if m.get("type") == "error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].get("code"), "buffer_limit_reached")
        results = [m for m in ws.sent if m.get("type") == "result"]
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["transcription"], "bounded sixty second speech")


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

        async def fake_gen(text: str, *, allow_fallback: bool = True) -> TargetTagSet:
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

        async def block_gen(_text: str, *, allow_fallback: bool = True) -> TargetTagSet:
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

    async def test_transcription_path_logs_no_transcript_text(self) -> None:
        spoken = "purple elephants waltz beneath moonlight"
        spec_failed = asyncio.Event()

        async def fake_gen(text: str, *, allow_fallback: bool = True) -> TargetTagSet:
            if not allow_fallback:
                spec_failed.set()
                raise RuntimeError(f"model returned junk for: {text}")
            return _tags()

        ts = MagicMock()
        ts.add_chunk = MagicMock(return_value=True)
        ts.should_transcribe = MagicMock(return_value=True)
        ts.transcribe_intermediate = AsyncMock(return_value=spoken)
        ts.transcribe_final = AsyncMock(return_value=spoken)
        ts.latest_text = spoken
        ts.reset = MagicMock()

        ws = _ScriptedWS([{"bytes": b"\x00\x01"}])
        logs: list[str] = []
        sink_id = logger.add(logs.append, level="DEBUG")
        try:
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
                await asyncio.wait_for(spec_failed.wait(), timeout=2.0)
                ws.push({"text": json.dumps({"type": "stop"})})
                ws.push({"type": "websocket.disconnect", "code": 1000})
                await asyncio.wait_for(endpoint_task, timeout=2.0)
        finally:
            logger.remove(sink_id)

        output = "".join(logs)
        self.assertIn("Firing speculative LLM", output)
        self.assertIn("Speculative analysis failed", output)
        self.assertTrue([m for m in ws.sent if m.get("type") == "result"])
        for word in spoken.split():
            self.assertNotIn(word, output)

    async def test_speculative_llm_failure_does_not_poison_cache_or_emit_preview(
        self,
    ) -> None:
        session = StreamingSession()
        ws = _ScriptedWS()
        fresh_tags = _tags(emotion=["hungry"], intent=["requesting_food"])

        async def fail_spec_succeed_final(
            text: str, *, allow_fallback: bool = True
        ) -> TargetTagSet:
            if not allow_fallback:
                raise RuntimeError("transient LLM outage")
            return fresh_tags

        with patch(f"{_MOD}.generate_target_tags", side_effect=fail_spec_succeed_final):
            await _speculative_analysis(session, _5W, ws)

            self.assertIsNone(session.speculative_cache.get())
            self.assertEqual(
                [m for m in ws.sent if m.get("type") == "analysis_preview"], []
            )

            # Final stop path must NOT see a poisoned fallback and must call LLM cleanly
            session.transcription.transcribe_final = AsyncMock(return_value=_5W)  # type: ignore[assignment]
            with patch(
                f"{_MOD}.select_and_encode",
                new_callable=AsyncMock,
                return_value=_result(),
            ) as mock_select:
                await _handle_stop(ws, session)

        mock_select.assert_awaited_once()
        self.assertIs(mock_select.call_args.kwargs["target_tags"], fresh_tags)

    async def test_preview_only_shows_tags_present_in_library(self) -> None:
        session = StreamingSession()
        ws = _ScriptedWS()
        raw = _tags(emotion=["reassured", "lonely"], intent=["made_up_intent"])
        library = [
            TaggedSample(
                id="X_A_1",
                file_path="a.wav",
                breed=BREED_DEFAULT,
                valence=0.0,
                arousal=0.5,
                context="Isolation",
                tags={"emotion": ["lonely"], "intent": ["seeking_companionship"]},
            )
        ]
        with (
            patch(f"{_MOD}.generate_target_tags", new_callable=AsyncMock, return_value=raw),
            patch(f"{_MOD}.get_samples", return_value=library),
        ):
            await _speculative_analysis(session, _5W, ws)

        previews = [m for m in ws.sent if m.get("type") == "analysis_preview"]
        self.assertEqual(len(previews), 1)
        self.assertEqual(previews[0]["emotion"], "lonely")
        self.assertEqual(previews[0]["intent"], "unknown")

    async def test_new_divergent_speculative_round_clears_stale_cache(self) -> None:
        """Stale round-1 cache must not be reused after a divergent round-2 speculative run."""
        round1_cached = asyncio.Event()
        round2_failed = asyncio.Event()

        stale_tags = _tags(emotion=["lonely"], reasoning="stale round 1")
        fresh_tags = _tags(emotion=["hungry"], intent=["requesting_food"], reasoning="fresh final")
        calls: list[tuple[str, bool]] = []

        async def fake_gen(text: str, *, allow_fallback: bool = True) -> TargetTagSet:
            calls.append((text, allow_fallback))
            if not allow_fallback and text == _5W:
                return stale_tags
            if not allow_fallback and text == _DIFF:
                round2_failed.set()
                raise RuntimeError("divergent speculative round failed")
            return fresh_tags

        ts = MagicMock()
        ts.add_chunk = MagicMock(return_value=True)
        ts.should_transcribe = MagicMock(side_effect=[True, True])
        ts.transcribe_intermediate = AsyncMock(side_effect=[_5W, _DIFF])
        # Final text reverts back to _5W (matches stale round-1 text if cache wasn't cleared)
        ts.transcribe_final = AsyncMock(return_value=_5W)
        ts.latest_text = _5W
        ts.reset = MagicMock()

        ws = _ScriptedWS([{"bytes": b"\x00\x01"}])
        orig_send = ws.send_json

        async def watch_send(data: dict) -> None:
            await orig_send(data)
            if data.get("type") == "analysis_preview":
                round1_cached.set()

        ws.send_json = watch_send  # type: ignore[method-assign]

        with (
            patch(f"{_MOD}.load_tagged_samples"),
            patch(f"{_MOD}.StreamingTranscriptionSession", return_value=ts),
            patch(f"{_MOD}.generate_target_tags", side_effect=fake_gen),
            patch(
                f"{_MOD}.select_and_encode",
                new_callable=AsyncMock,
                return_value=_result(),
            ) as mock_select,
        ):
            endpoint_task = asyncio.create_task(ws_translate(ws))
            # Wait for round 1 to populate speculative_cache and emit preview
            await asyncio.wait_for(round1_cached.wait(), timeout=2.0)

            # Trigger divergent round 2 whose speculative LLM fails
            ws.push({"bytes": b"\x02\x03"})
            await asyncio.wait_for(round2_failed.wait(), timeout=2.0)

            # Stop with final text == _5W; stale round-1 cache must NOT be reused
            ws.push({"text": json.dumps({"type": "stop"})})
            ws.push({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(endpoint_task, timeout=2.0)

        self.assertIn((_5W, True), calls)
        mock_select.assert_awaited_once()
        self.assertIs(mock_select.call_args.kwargs["target_tags"], fresh_tags)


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
            session.speculative_cache.store(_5W, _tags())
            spec_can_finish.set()

        session = StreamingSession()
        session.transcription.transcribe_final = gated_final  # type: ignore[assignment]
        session._speculative_text = _5W
        session._speculative_task = asyncio.create_task(gated_spec())

        ws = _ScriptedWS()
        with (
            patch(f"{_MOD}.generate_target_tags", new_callable=AsyncMock) as mock_gen,
            patch(f"{_MOD}.select_and_encode", new_callable=AsyncMock, return_value=_result()),
        ):
            await asyncio.wait_for(_handle_stop(ws, session), timeout=2.0)

        self.assertTrue(spec_can_finish.is_set())
        mock_gen.assert_not_called()
        self.assertEqual(len([m for m in ws.sent if m.get("type") == "result"]), 1)

    async def test_cache_miss_cancels_speculative_immediately_without_waiting(self) -> None:
        session = StreamingSession()
        session.transcription.transcribe_final = AsyncMock(return_value=_DIFF)  # type: ignore[assignment]
        session._speculative_text = _5W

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

        ws = _ScriptedWS()
        with (
            patch(f"{_MOD}.asyncio.wait_for") as mock_wait_for,
            patch(
                f"{_MOD}.generate_target_tags",
                new_callable=AsyncMock,
                return_value=_tags(),
            ) as mock_gen,
            patch(f"{_MOD}.select_and_encode", new_callable=AsyncMock, return_value=_result()),
        ):
            await _handle_stop(ws, session)

        mock_wait_for.assert_not_called()
        self.assertTrue(spec_cancelled.is_set())
        mock_gen.assert_awaited_once_with(_DIFF)
        self.assertEqual(len([m for m in ws.sent if m.get("type") == "result"]), 1)

    async def test_empty_final_text_cancels_speculative_immediately(self) -> None:
        session = StreamingSession()
        session.transcription.transcribe_final = AsyncMock(return_value="")  # type: ignore[assignment]
        session._speculative_text = _5W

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

        ws = _ScriptedWS()
        with patch(f"{_MOD}.asyncio.wait_for") as mock_wait_for:
            await _handle_stop(ws, session)

        mock_wait_for.assert_not_called()
        self.assertTrue(spec_cancelled.is_set())
        errors = [m["detail"] for m in ws.sent if m.get("type") == "error"]
        self.assertEqual(errors, ["No speech detected"])

    async def test_similar_speculative_timeout_cancels_and_calls_llm(self) -> None:
        session = StreamingSession()
        session.transcription.transcribe_final = AsyncMock(return_value=_5W)  # type: ignore[assignment]
        session._speculative_text = _5W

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
        mock_gen.assert_awaited_once_with(_5W)
        self.assertEqual(len([m for m in ws.sent if m.get("type") == "result"]), 1)

    async def test_outer_cancellation_cancels_final_and_speculative_tasks(self) -> None:
        session = StreamingSession()
        final_started = asyncio.Event()
        final_cancelled = asyncio.Event()
        spec_started = asyncio.Event()
        spec_cancelled = asyncio.Event()

        async def blocked_final() -> str:
            final_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                final_cancelled.set()
                raise
            return ""

        async def blocked_spec() -> None:
            spec_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                spec_cancelled.set()
                raise

        session.transcription.transcribe_final = blocked_final  # type: ignore[assignment]
        session._speculative_text = _5W
        session._speculative_task = asyncio.create_task(blocked_spec())
        await asyncio.wait_for(spec_started.wait(), timeout=2.0)

        ws = _ScriptedWS()
        handle = asyncio.create_task(_handle_stop(ws, session))
        await asyncio.wait_for(final_started.wait(), timeout=2.0)
        handle.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await handle

        await asyncio.wait_for(final_cancelled.wait(), timeout=2.0)
        await asyncio.wait_for(spec_cancelled.wait(), timeout=2.0)
        self.assertTrue(final_cancelled.is_set())
        self.assertTrue(spec_cancelled.is_set())
        await session.areset()

    async def test_final_transcription_failure_falls_back_to_latest_text(self) -> None:
        session = StreamingSession()
        session.transcription.transcribe_final = AsyncMock(  # type: ignore[assignment]
            side_effect=RuntimeError("Whisper unavailable")
        )
        session.transcription._latest_text = "fallback transcript"
        logs: list[str] = []
        self.addCleanup(logger.remove, logger.add(logs.append, level="DEBUG"))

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
        self.assertIn("RuntimeError", "".join(logs))
        self.assertNotIn("Whisper unavailable", "".join(logs))

    async def test_session_reset_between_utterances_and_config_update(self) -> None:
        """Stop resets buffer/cache while keeping breed_preference and recent samples."""
        seen_breeds: list[str | None] = []
        seen_recent: list[list[str]] = []

        async def capture_select(target_tags, breed_preference=None, recent_ids=None):
            seen_breeds.append(breed_preference)
            seen_recent.append(list(recent_ids))
            recent_ids.append(f"returned_{len(seen_recent)}")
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
        self.assertEqual(seen_recent, [[], ["returned_1"]])
        self.assertEqual(len(StreamingSession().recent_sample_ids), 0)
        # Called after each stop + once in finally on disconnect
        self.assertGreaterEqual(ts.reset.call_count, 3)


class TestPaidCallsNeedNewInput(unittest.IsolatedAsyncioTestCase):
    async def test_same_intermediate_text_twice_fires_one_speculative_call(self) -> None:
        session = StreamingSession()
        session.transcription.transcribe_intermediate = AsyncMock(  # type: ignore[assignment]
            side_effect=[_6W, f" {_6W} "]
        )
        ws = _ScriptedWS()
        with (
            patch(f"{_MOD}.generate_target_tags", new_callable=AsyncMock, return_value=_tags()) as gen,
            patch(f"{_MOD}.restrict_to_library", side_effect=lambda tags, _s: tags),
            patch(f"{_MOD}.get_samples", return_value=[]),
        ):
            for _ in range(2):
                await _run_intermediate_transcription(session, ws, session.generation)
                await session._speculative_task
        gen.assert_awaited_once_with(_6W, allow_fallback=False)
        await session.areset()

    async def test_stop_with_too_little_audio_skips_whisper_and_reports_no_speech(
        self,
    ) -> None:
        session = StreamingSession()
        session.transcription.add_chunk(
            b"\x00" * (session.transcription.MIN_FINAL_BUFFER_SIZE - 2)
        )
        ws = _ScriptedWS()
        with patch.object(
            session.transcription, "_call_whisper", new_callable=AsyncMock
        ) as whisper:
            await _handle_stop(ws, session)

        whisper.assert_not_awaited()
        self.assertEqual(
            ws.sent,
            [
                {"type": "transcription", "text": "", "is_final": True},
                {"type": "error", "detail": "No speech detected"},
            ],
        )

    async def _drive_endpoint(
        self, frames: list[tuple[float, bytes]], *, stop: bool
    ) -> tuple[list[str], int, int]:
        """Feed (time, bytes) frames through ws_translate on a fake clock with 1 s Whisper latency.

        Returns the Whisper (buffered seconds) and LLM (word count) call sequence,
        the buffer size before stop or disconnect, and the buffer cap.
        """
        now = 0.0
        events: list[str] = []
        pending: list[tuple[float, asyncio.Event]] = []
        ts = sts.StreamingTranscriptionSession()
        words = "one two three four five six seven eight nine ten".split() * 20

        async def fake_whisper() -> str:
            size = ts.buffer_size
            events.append(f"W{size / 32000:g}")
            done = asyncio.Event()
            pending.append((now + 1.0, done))
            await done.wait()
            return " ".join(words[: int(size / 16000)])

        async def fake_llm(text: str, *, allow_fallback: bool = True) -> TargetTagSet:
            events.append(f"L{len(text.split())}")
            return _tags()

        async def settle() -> None:
            for _ in range(10):
                await asyncio.sleep(0)

        async def release_due(until: float) -> None:
            nonlocal now
            while pending and pending[0][0] <= until:
                now, done = pending.pop(0)
                done.set()
                await settle()
            now = until

        ws = _ScriptedWS()
        with (
            patch.object(sts, "time", MagicMock(monotonic=lambda: now)),
            patch.object(ts, "_call_whisper", side_effect=fake_whisper),
            patch(f"{_MOD}.load_tagged_samples"),
            patch(f"{_MOD}.StreamingTranscriptionSession", return_value=ts),
            patch(f"{_MOD}.generate_target_tags", side_effect=fake_llm),
            patch(f"{_MOD}.restrict_to_library", side_effect=lambda tags, _s: tags),
            patch(f"{_MOD}.get_samples", return_value=[]),
            patch(f"{_MOD}.select_and_encode", new_callable=AsyncMock, return_value=_result()),
        ):
            endpoint = asyncio.create_task(ws_translate(ws))
            for at, data in frames:
                await release_due(at)
                ws.push({"bytes": data})
                await settle()
            buffered, cap = ts.buffer_size, ts.max_buffer_bytes
            if stop:
                ws.push({"text": json.dumps({"type": "stop"})})
                for _ in range(100):
                    if any(m.get("type") in ("result", "error") and m.get("code") is None for m in ws.sent):
                        break
                    await release_due(now + 1.0)
                    await settle()
                else:
                    self.fail("stop produced no result or error")
            ws.push({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(endpoint, timeout=2.0)
        return events, buffered, cap

    async def test_real_time_utterances_keep_their_call_sequence(self) -> None:
        """256 ms frames: Whisper calls (buffered seconds) and LLM calls (word count) as before the fix."""
        expected = {
            8: "W1.024 W4.608 L9 W7.936",
            10: "W1.024 W4.608 L9 W8.192 L16 W9.984",
            30: "W1.024 W4.608 L9 W8.192 L16 W11.776 L23 W15.36 L30 W18.944 L37 "
            "W22.528 L45 W26.112 L52 W29.696 W29.952",
            60: "W1.024 W4.608 L9 W8.192 L16 W11.776 L23 W15.36 L30 W18.944 L37 "
            "W22.528 L45 W26.112 L52 W29.696 L59 W33.28 L66 W36.864 L73 W40.448 "
            "L80 W44.032 L88 W47.616 L95 W51.2 L102 W54.784 L109 W58.368 L116 W59.904",
        }
        for seconds, sequence in expected.items():
            frames = [(i * 0.256, b"\x00" * 8192) for i in range(1, int(seconds / 0.256) + 1)]
            events, _, _ = await self._drive_endpoint(frames, stop=True)
            self.assertEqual(" ".join(events), sequence, seconds)

    async def test_full_buffer_then_small_frames_for_an_hour(self) -> None:
        fill = [(i * 1.0, b"\x00" * MAX_CHUNK_BYTES) for i in range(8)]
        trickle = [(8.0 + i * 3.0, b"\x00\x00") for i in range(1200)]
        events, buffered, cap = await self._drive_endpoint(fill + trickle, stop=False)

        whisper = [e for e in events if e.startswith("W")]
        self.assertEqual(buffered, cap)
        self.assertNotIn(f"W{cap / 32000:g}", whisper)
        self.assertLessEqual(len(whisper), 8)

    async def test_trickle_is_bounded_by_buffered_audio_not_elapsed_time(self) -> None:
        one_second = b"\x00" * sts.StreamingTranscriptionSession.MIN_BUFFER_SIZE
        # The second second arrives while the first call is in flight and must count as new audio.
        head = [(0.0, one_second), (0.5, one_second)]
        trickle = [(i * 2.6, b"\x00\x00") for i in range(1, 1385)]
        events, buffered, _ = await self._drive_endpoint(head + trickle, stop=False)

        whisper = [e for e in events if e.startswith("W")]
        self.assertEqual(len(whisper), 2)
        self.assertEqual(len(whisper), buffered // len(one_second))

if __name__ == "__main__":
    unittest.main()
