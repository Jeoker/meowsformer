"""
Focused tests for main.py (routes, health, lifespan, stats, CORS, logging, SPA fallback)
and app/request_stats.py.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import main as main_module
from app import request_stats
from app.core.config import Settings
from main import create_app


def _collect_route_paths(app) -> list[str]:
    paths: list[str] = []
    for route in app.routes:
        if hasattr(route, "path"):
            paths.append(route.path)
            continue
        original_router = getattr(route, "original_router", None)
        include_context = getattr(route, "include_context", None)
        if original_router is not None and include_context is not None:
            prefix = include_context.prefix
            paths.extend(f"{prefix}{child.path}" for child in original_router.routes)
    return paths


class TestMainRoutesAndHealth(unittest.TestCase):
    def setUp(self) -> None:
        request_stats.configure(None)
        request_stats.reset()

    def test_only_mainline_routes_are_registered(self) -> None:
        app = create_app(ui_static_dir=Path("/nonexistent/ui"))
        paths = _collect_route_paths(app)
        self.assertIn("/health", paths)
        self.assertIn("/stats", paths)
        self.assertIn("/ws/translate", paths)
        self.assertNotIn("/api/translate", paths)
        self.assertNotIn("/api/v1/translate", paths)
        self.assertEqual([p for p in paths if "/auth" in p], [])

    def test_health_and_stats_and_no_app_log_created(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_log = Path(tmp) / "app.log"
            app = create_app(ui_static_dir=Path("/nonexistent/ui"))

            with (
                patch.object(main_module, "settings", Settings(_env_file=None, LOG_FILE=None, STATS_FILE=None)),
                TestClient(app) as client,
            ):
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                body = health.json()
                self.assertEqual(body["status"], "ok")
                self.assertEqual(body["app"], "Meowsformer")
                self.assertGreater(body["samples_loaded"], 0)

                stats = client.get("/stats")
                self.assertEqual(stats.status_code, 200)
                stats_body = stats.json()
                self.assertIn("total_translate_calls", stats_body)
                self.assertIn("requests_by_path", stats_body)

            self.assertFalse(app_log.exists())
            self.assertFalse((Path.cwd() / "app.log").exists())

    def test_cors_never_combines_wildcard_with_credentials(self) -> None:
        cfg = Settings(_env_file=None, CORS_ALLOW_ORIGINS="*")
        with patch.object(main_module, "settings", cfg):
            app = create_app(ui_static_dir=Path("/nonexistent/ui"))

        with TestClient(app) as client:
            resp = client.options(
                "/health",
                headers={
                    "Origin": "https://example.com",
                    "Access-Control-Request-Method": "GET",
                },
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "*")
        self.assertIsNone(resp.headers.get("access-control-allow-credentials"))


class TestRequestStatsAndLifespanPersistence(unittest.TestCase):
    def setUp(self) -> None:
        request_stats.configure(None)
        request_stats.reset()

    def tearDown(self) -> None:
        request_stats.configure(None)
        request_stats.reset()

    def test_cardinality_cap_and_translate_count(self) -> None:
        request_stats.increment("/ws/translate")
        request_stats.increment("/ws/translate")
        for i in range(request_stats.MAX_TRACKED_PATHS + 25):
            request_stats.increment(f"/probe/{i}")

        payload = request_stats.stats_payload()
        self.assertEqual(payload["total_translate_calls"], 2)
        self.assertIn(request_stats.OTHER_PATH_BUCKET, payload["requests_by_path"])
        self.assertLessEqual(
            len(payload["requests_by_path"]), request_stats.MAX_TRACKED_PATHS + 1
        )

    def test_lifespan_persists_stats_only_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stats_path = Path(tmp) / "nested" / "stats.json"
            cfg = Settings(_env_file=None, STATS_FILE=str(stats_path), LOG_FILE=None)
            app = create_app(ui_static_dir=Path("/nonexistent/ui"))

            with (
                patch.object(main_module, "settings", cfg),
                TestClient(app) as client,
            ):
                client.get("/health")

            self.assertTrue(stats_path.exists())
            saved = json.loads(stats_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(saved.get("/health", 0), 1)


class TestSPAHistoryFallback(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.static_dir = Path(self._tmp.name)
        (self.static_dir / "index.html").write_text(
            "<!doctype html><div id='app'>Meowsformer SPA</div>",
            encoding="utf-8",
        )
        (self.static_dir / "ads.txt").write_text(
            "google.com, pub-5131422115935645, DIRECT\n",
            encoding="utf-8",
        )
        assets_dir = self.static_dir / "assets"
        assets_dir.mkdir()
        (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

        app = create_app(ui_static_dir=self.static_dir)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.client.close()
        self._tmp.cleanup()

    def test_root_and_client_routes_fallback_to_index_html(self) -> None:
        for route in ("/", "/about", "/privacy"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Expected 200 for {route}")
            self.assertIn("Meowsformer SPA", resp.text)

    def test_existing_static_files_are_served_directly(self) -> None:
        ads = self.client.get("/ads.txt")
        self.assertEqual(ads.status_code, 200)
        self.assertIn("pub-5131422115935645", ads.text)

        js = self.client.get("/assets/app.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("console.log", js.text)

    def test_missing_assets_and_reserved_paths_return_404(self) -> None:
        for path in ("/assets/missing.js", "/missing.wav", "/api/translate", "/ws/unknown"):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 404, f"Expected 404 for {path}")

    def test_path_traversal_is_rejected(self) -> None:
        resp = self.client.get("/%2e%2e/main.py")
        self.assertEqual(resp.status_code, 404)

    def test_health_route_takes_precedence_over_spa(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
