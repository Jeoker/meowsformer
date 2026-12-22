"""
Focused tests for app/services/sound_selection_service.py.
"""

from __future__ import annotations

import asyncio
import base64
import random
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import app.services.sample_matcher as matcher
import app.services.sound_selection_service as sss
from app.schemas.ws_messages import TargetTagSet
from app.services.sample_matcher import MatchResult, TaggedSample
from tests.shared_params import BREED_DEFAULT, MODEL_OPENAI_DEFAULT


def _tagged(sample_id: str, file_path: str, emotion: list[str]) -> TaggedSample:
    return TaggedSample(
        id=sample_id,
        file_path=file_path,
        breed=BREED_DEFAULT,
        valence=0.5,
        arousal=0.8,
        context="Food",
        tags={"emotion": emotion},
    )


class TestSystemPrompt(unittest.TestCase):
    def tearDown(self) -> None:
        matcher._samples = []
        matcher._loaded = False

    def test_prompt_excludes_breed_voice_and_lists_active_dimensions(self) -> None:
        prompt = sss._system_prompt()
        self.assertNotIn("breed_voice", prompt)
        for dim in ("**emotion**", "**intent**", "**acoustic**", "**social_context**"):
            self.assertIn(dim, prompt)

    def test_prompt_lists_only_tags_present_in_library(self) -> None:
        library = [_tagged("X_A_1", "a.wav", ["hungry"])]
        with patch.object(sss, "get_samples", return_value=library):
            prompt = sss._system_prompt()
        self.assertIn("hungry", prompt)
        self.assertNotIn("lonely", prompt)


class TestGenerateTargetTags(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        sss._client = None

    def tearDown(self) -> None:
        sss._client = None

    async def test_calls_async_instructor_with_model_and_schema(self) -> None:
        expected = TargetTagSet(
            emotion=["hungry"],
            intent=["requesting_food"],
            acoustic=["high_pitch"],
            social_context=["feeding_time"],
            reasoning="Hungry greeting.",
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=expected)

        with (
            patch.object(sss, "_get_client", return_value=mock_client),
            patch.object(sss, "settings") as mock_settings,
        ):
            mock_settings.LLM_MODEL = MODEL_OPENAI_DEFAULT
            result = await sss.generate_target_tags("Dinner time!")

        self.assertIs(result, expected)
        kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["model"], MODEL_OPENAI_DEFAULT)
        self.assertIs(kwargs["response_model"], TargetTagSet)

    async def test_fallback_sanitizes_internal_exception_details(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=RuntimeError("sk-secret-token-leaked upstream 500")
        )

        with patch.object(sss, "_get_client", return_value=mock_client):
            result = await sss.generate_target_tags("Hello kitty")

        self.assertEqual(result.emotion, ["calm"])
        self.assertEqual(result.intent, ["expressing_comfort"])
        self.assertNotIn("sk-secret", result.reasoning)
        self.assertNotIn("500", result.reasoning)

    async def test_allow_fallback_false_raises_for_speculative_callers(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=RuntimeError("transient speculative failure")
        )

        with patch.object(sss, "_get_client", return_value=mock_client):
            with self.assertRaises(RuntimeError):
                await sss.generate_target_tags("Hello kitty", allow_fallback=False)

    async def test_cancelled_error_propagates(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=asyncio.CancelledError()
        )
        with patch.object(sss, "_get_client", return_value=mock_client):
            with self.assertRaises(asyncio.CancelledError):
                await sss.generate_target_tags("Cancel me")


class TestSpeculativeCache(unittest.TestCase):
    def test_store_similarity_and_clear(self) -> None:
        cache = sss.SpeculativeCache()
        tags = TargetTagSet(emotion=["calm"], reasoning="ok")

        self.assertFalse(cache.is_similar("anything"))
        cache.store("hello kitty dinner time", tags)
        self.assertTrue(cache.is_similar("hello kitty dinner time now"))
        self.assertFalse(cache.is_similar("completely different sentence about weather"))
        self.assertIs(cache.get(), tags)

        cache.clear()
        self.assertIsNone(cache.get())
        self.assertFalse(cache.is_similar("hello kitty dinner time"))


class TestSelectAndEncode(unittest.IsolatedAsyncioTestCase):
    async def test_skips_missing_wav_and_encodes_existing_file(self) -> None:
        target = TargetTagSet(emotion=["hungry"], reasoning="Dinner call.")
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            wav_rel = Path("raw_data/catmeows/dataset/ok.wav")
            wav_abs = assets / wav_rel
            wav_abs.parent.mkdir(parents=True, exist_ok=True)
            raw_bytes = b"RIFFdemoWAVpayload"
            wav_abs.write_bytes(raw_bytes)

            missing_match = MatchResult(
                sample=TaggedSample(
                    id="missing",
                    file_path="raw_data/catmeows/dataset/missing.wav",
                    breed=BREED_DEFAULT,
                    valence=0.5,
                    arousal=0.8,
                    context="Food",
                    tags={"emotion": ["hungry"]},
                ),
                score=1.2,
                matched_tags={"emotion": ["hungry"]},
            )
            ok_match = MatchResult(
                sample=TaggedSample(
                    id="ok",
                    file_path=str(wav_rel),
                    breed=BREED_DEFAULT,
                    valence=0.5,
                    arousal=0.8,
                    context="Food",
                    tags={"emotion": ["hungry"]},
                ),
                score=1.05,  # verify clamp even if caller passes > 1.0
                matched_tags={"emotion": ["hungry"]},
            )

            with (
                patch.object(sss, "ASSETS_DIR", assets),
                patch.object(
                    sss,
                    "find_best_match",
                    return_value=[missing_match, ok_match],
                ),
            ):
                res = await sss.select_and_encode(
                    target_tags=target,
                    breed_preference=BREED_DEFAULT,
                )

        self.assertIsNotNone(res)
        self.assertEqual(res.selected_sample.sample_id, "ok")
        self.assertLessEqual(res.selected_sample.match_score, 1.0)
        self.assertEqual(base64.b64decode(res.audio_base64), raw_bytes)
        self.assertEqual(res.reasoning, "Dinner call.")

    async def test_returns_none_when_no_matches_or_no_wavs(self) -> None:
        target = TargetTagSet(emotion=["hungry"])
        with patch.object(sss, "find_best_match", return_value=[]):
            self.assertIsNone(await sss.select_and_encode(target))

        missing_only = MatchResult(
            sample=TaggedSample(
                id="missing",
                file_path="does/not/exist.wav",
                breed=BREED_DEFAULT,
                valence=0.0,
                arousal=0.5,
                context="Food",
                tags={},
            ),
            score=0.5,
            matched_tags={},
        )
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(sss, "ASSETS_DIR", Path(tmp)),
                patch.object(sss, "find_best_match", return_value=[missing_only]),
            ):
                self.assertIsNone(await sss.select_and_encode(target))

    async def test_gives_up_after_max_pick_attempts(self) -> None:
        target = TargetTagSet(emotion=["hungry"])
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            (assets / "ok.wav").write_bytes(b"RIFF")

            def ranked(missing_count: int) -> list[MatchResult]:
                results = [
                    MatchResult(
                        sample=_tagged(f"X_M{i}_{i}", f"missing{i}.wav", ["hungry"]),
                        score=1.0 - 0.1 * i,
                    )
                    for i in range(missing_count)
                ]
                results.append(
                    MatchResult(
                        sample=_tagged("X_OK_1", "ok.wav", ["hungry"]),
                        score=1.0 - 0.1 * missing_count,
                    )
                )
                return results

            with patch.object(sss, "ASSETS_DIR", assets):
                with patch.object(
                    sss, "find_best_match", return_value=ranked(4)
                ):
                    res = await sss.select_and_encode(target)
                    self.assertEqual(res.selected_sample.sample_id, "X_OK_1")
                with patch.object(
                    sss, "find_best_match", return_value=ranked(5)
                ):
                    self.assertIsNone(await sss.select_and_encode(target))

    async def test_same_target_on_one_connection_rotates_samples(self) -> None:
        target = TargetTagSet(emotion=["hungry"])
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            library = []
            for i in range(3):
                (assets / f"{i}.wav").write_bytes(b"RIFF" + bytes([i]))
                library.append(_tagged(f"X_C{i}_{i}", f"{i}.wav", ["hungry"]))
            recent: deque[str] = deque(maxlen=matcher.RECENT_WINDOW)
            rng = random.Random(0)
            with (
                patch.object(sss, "ASSETS_DIR", assets),
                patch.object(matcher, "get_samples", return_value=library),
            ):
                picks = [
                    (await sss.select_and_encode(target, recent_ids=recent, rng=rng))
                    .selected_sample.sample_id
                    for _ in range(5)
                ]
        self.assertEqual(len(set(picks)), 3)
        self.assertEqual(list(recent)[-1], picks[-1])


if __name__ == "__main__":
    unittest.main()
