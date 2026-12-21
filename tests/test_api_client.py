"""
Focused tests for app/core/api_client.py and app/core/config.py.
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import app.services.sound_selection_service as _sss
import app.services.streaming_transcription_service as _sts
from app.core.api_client import (
    get_async_instructor_client,
    get_async_openai_client,
    get_openai_client,
)
from app.core.config import Settings
from tests.shared_params import MODEL_OPENAI_DEFAULT


class TestClientFactories(unittest.TestCase):
    """Client factories create fresh OpenAI / AsyncOpenAI / AsyncInstructor instances."""

    def test_get_openai_client_uses_api_key(self) -> None:
        with (
            patch("app.core.api_client.settings") as mock_settings,
            patch("app.core.api_client.OpenAI") as mock_openai,
        ):
            mock_settings.OPENAI_API_KEY = "sk-sync-key"
            mock_openai.side_effect = lambda **_kw: MagicMock()
            c1 = get_openai_client()
            c2 = get_openai_client()

        self.assertIsNot(c1, c2)
        self.assertEqual(mock_openai.call_count, 2)
        mock_openai.assert_called_with(api_key="sk-sync-key")
        self.assertNotIn("base_url", mock_openai.call_args.kwargs)

    def test_get_async_openai_client_uses_api_key(self) -> None:
        with (
            patch("app.core.api_client.settings") as mock_settings,
            patch("app.core.api_client.AsyncOpenAI") as mock_async_openai,
        ):
            mock_settings.OPENAI_API_KEY = "sk-async-key"
            mock_async_openai.side_effect = lambda **_kw: MagicMock()
            c1 = get_async_openai_client()
            c2 = get_async_openai_client()

        self.assertIsNot(c1, c2)
        self.assertEqual(mock_async_openai.call_count, 2)
        mock_async_openai.assert_called_with(api_key="sk-async-key")
        self.assertNotIn("base_url", mock_async_openai.call_args.kwargs)

    def test_get_async_instructor_client_wraps_async_openai(self) -> None:
        fake_async = MagicMock(name="async_openai")
        fake_instructor = MagicMock(name="async_instructor")
        with (
            patch(
                "app.core.api_client.get_async_openai_client",
                return_value=fake_async,
            ) as mock_factory,
            patch(
                "app.core.api_client.instructor.from_openai",
                return_value=fake_instructor,
            ) as mock_wrap,
        ):
            result = get_async_instructor_client()

        mock_factory.assert_called_once()
        mock_wrap.assert_called_once_with(fake_async)
        self.assertIs(result, fake_instructor)


class TestConfigSettings(unittest.TestCase):
    """Settings schema keeps only active mainline fields and safe defaults."""

    def test_defaults_and_removed_legacy_fields(self) -> None:
        fields = Settings.model_fields
        self.assertEqual(fields["LLM_MODEL"].default, MODEL_OPENAI_DEFAULT)
        self.assertEqual(fields["WHISPER_LANGUAGE"].default, "")
        self.assertIsNone(fields["LOG_FILE"].default)
        self.assertIsNone(fields["STATS_FILE"].default)

        for removed in (
            "CHROMA_DB_PATH",
            "JWT_SECRET_KEY",
            "JWT_ALGORITHM",
            "JWT_ACCESS_TOKEN_EXPIRE_MINUTES",
        ):
            self.assertNotIn(removed, fields)

    def test_cors_origins_parsing(self) -> None:
        default_cfg = Settings(_env_file=None, CORS_ALLOW_ORIGINS="")
        self.assertEqual(
            default_cfg.cors_origins,
            ["http://localhost:5173", "http://127.0.0.1:5173"],
        )

        wildcard_cfg = Settings(_env_file=None, CORS_ALLOW_ORIGINS="*")
        self.assertEqual(wildcard_cfg.cors_origins, ["*"])

        explicit_cfg = Settings(
            _env_file=None,
            CORS_ALLOW_ORIGINS=" https://meowsformer.app , http://localhost:5173 ",
        )
        self.assertEqual(
            explicit_cfg.cors_origins,
            ["https://meowsformer.app", "http://localhost:5173"],
        )


class TestServiceClientLazyCache(unittest.TestCase):
    """Streaming services lazily instantiate and cache their async OpenAI clients."""

    def setUp(self) -> None:
        _sts._client = None
        _sss._client = None

    def tearDown(self) -> None:
        _sts._client = None
        _sss._client = None

    def test_streaming_transcription_caches_async_client(self) -> None:
        c1, c2 = MagicMock(name="c1"), MagicMock(name="c2")
        with patch(
            "app.services.streaming_transcription_service.get_async_openai_client",
            side_effect=[c1, c2],
        ) as mock_factory:
            self.assertIs(_sts._get_client(), c1)
            self.assertIs(_sts._get_client(), c1)
            mock_factory.assert_called_once()
            _sts._client = None
            self.assertIs(_sts._get_client(), c2)
            self.assertEqual(mock_factory.call_count, 2)

    def test_sound_selection_caches_async_instructor_client(self) -> None:
        c1, c2 = MagicMock(name="c1"), MagicMock(name="c2")
        with patch(
            "app.services.sound_selection_service.get_async_instructor_client",
            side_effect=[c1, c2],
        ) as mock_factory:
            self.assertIs(_sss._get_client(), c1)
            self.assertIs(_sss._get_client(), c1)
            mock_factory.assert_called_once()
            _sss._client = None
            self.assertIs(_sss._get_client(), c2)
            self.assertEqual(mock_factory.call_count, 2)


if __name__ == "__main__":
    unittest.main()
