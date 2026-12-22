from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from loguru import logger

from app import request_stats
from app.api.ws_endpoints import router as ws_router
from app.core.config import settings
from app.services.sample_matcher import get_samples, load_tagged_samples

_LOG_SINK_ID: Optional[int] = None
_STDERR_SINK_ID: Optional[int] = None
# Stdlib loggers of the libraries on the request path. Their messages can quote
# prompts or model output (some instructor versions log validation errors verbatim),
# and OPENAI_LOG makes openai attach a root handler.
_SILENCED_LIBRARY_LOGGERS = ("instructor", "openai", "httpx", "httpcore")
_RESERVED_PREFIXES = ("api/", "ws/", "assets/")
_RESERVED_EXACT = frozenset({"api", "ws"})


def configure_logging(log_file: Optional[str] = None) -> Optional[int]:
    """Set up log sinks (never at import time); a file sink only when configured."""
    global _LOG_SINK_ID, _STDERR_SINK_ID
    # diagnose=False: loguru's default prints local variables, such as transcripts, in tracebacks.
    if _STDERR_SINK_ID is None:
        logger.remove()
        _STDERR_SINK_ID = logger.add(sys.stderr, diagnose=False)
    for name in _SILENCED_LIBRARY_LOGGERS:
        library_logger = logging.getLogger(name)
        library_logger.handlers = [logging.NullHandler()]
        library_logger.propagate = False
    target = (log_file if log_file is not None else settings.LOG_FILE) or ""
    target = target.strip()
    if not target:
        return None
    if _LOG_SINK_ID is not None:
        return _LOG_SINK_ID
    _LOG_SINK_ID = logger.add(target, rotation="500 MB", diagnose=False)
    return _LOG_SINK_ID


def _register_spa_routes(application: FastAPI, static_dir: Path) -> None:
    """Serve built Vue SPA assets with history fallback for client-side routes."""
    resolved_root = static_dir.resolve()
    index_html = resolved_root / "index.html"
    if not index_html.is_file():
        return

    @application.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        normalized = full_path.lstrip("/")

        if normalized:
            candidate = (resolved_root / normalized).resolve()
            try:
                candidate.relative_to(resolved_root)
            except ValueError:
                raise HTTPException(status_code=404, detail="Not found")

            if candidate.is_file():
                return FileResponse(candidate)

            last_segment = normalized.rstrip("/").rsplit("/", 1)[-1]
            if (
                normalized in _RESERVED_EXACT
                or normalized.startswith(_RESERVED_PREFIXES)
                or "." in last_segment
            ):
                raise HTTPException(status_code=404, detail="Not found")

        return FileResponse(index_html)


def create_app(ui_static_dir: Optional[Path] = None) -> FastAPI:
    """Create and configure the Meowsformer FastAPI application."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        configure_logging()
        logger.info("Starting up Meowsformer...")

        try:
            load_tagged_samples()
            logger.info("Tagged samples loaded for matching engine.")
        except Exception as e:
            logger.warning("Could not load tagged samples: {}", e)

        request_stats.configure(settings.STATS_FILE)
        request_stats.load()
        save_task = asyncio.create_task(request_stats.periodic_save())
        logger.info(
            "Stats initialized (file={}): {}",
            request_stats.get_stats_file() or "in-memory",
            request_stats.snapshot_for_log(),
        )

        try:
            yield
        finally:
            save_task.cancel()
            try:
                await save_task
            except asyncio.CancelledError:
                pass
            request_stats.save()
            logger.info("Meowsformer shutdown complete.")

    application = FastAPI(
        title="Meowsformer",
        debug=settings.DEBUG_MODE,
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def count_requests(request: Request, call_next):
        request_stats.increment(request.url.path)
        return await call_next(request)

    # Spec-compliant CORS: never combine wildcard origins with allow_credentials=True.
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.get("/health")
    async def health_check():
        """Health and readiness probe."""
        samples = get_samples()
        return {
            "status": "ok",
            "app": "Meowsformer",
            "samples_loaded": len(samples),
        }

    @application.get("/stats")
    async def get_stats():
        """In-process request counter summary."""
        return request_stats.stats_payload()

    # Mainline WebSocket translation router (/ws/translate)
    application.include_router(ws_router)

    # Vue SPA (Docker / production): built to static/ui by Dockerfile multi-stage build
    static_dir = (
        ui_static_dir
        if ui_static_dir is not None
        else Path(__file__).resolve().parent / "static" / "ui"
    )
    if static_dir.is_dir():
        _register_spa_routes(application, static_dir)

    return application


app = create_app()

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=settings.DEBUG_MODE)
