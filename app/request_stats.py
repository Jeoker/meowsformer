"""In-process HTTP/WebSocket request counters with optional JSON persistence."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

from loguru import logger

TRANSLATE_PATHS = frozenset({"/ws/translate"})
MAX_TRACKED_PATHS = 200
OTHER_PATH_BUCKET = "__other__"

_start_time: float = time.time()
_stats_file: Optional[Path] = None
_request_counts: defaultdict[str, int] = defaultdict(int)


def configure(stats_file: Optional[str | Path]) -> None:
    """Configure optional persistence path (None/empty keeps stats in memory only)."""
    global _stats_file
    if stats_file is None:
        _stats_file = None
        return
    raw = str(stats_file).strip()
    _stats_file = Path(raw) if raw else None


def get_stats_file() -> Optional[Path]:
    """Return the configured stats persistence path, if any."""
    return _stats_file


def load() -> None:
    """Load persisted request counts if a stats file is configured and exists."""
    global _request_counts
    if _stats_file is None or not _stats_file.exists():
        return
    try:
        raw = json.loads(_stats_file.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            loaded: defaultdict[str, int] = defaultdict(int)
            for k, v in raw.items():
                if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    loaded[k] = v
            _request_counts = loaded
    except Exception as e:
        logger.warning("Could not load stats from {}: {}", _stats_file, e)


def save() -> None:
    """Atomically persist request counts when a stats file is configured."""
    if _stats_file is None:
        return
    tmp_path: Optional[Path] = None
    try:
        _stats_file.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(dict(_request_counts))
        fd, tmp_name = tempfile.mkstemp(
            dir=str(_stats_file.parent),
            prefix=f".{_stats_file.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_path, _stats_file)
    except Exception as e:
        logger.warning("Could not save stats to {}: {}", _stats_file, e)
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


async def periodic_save(interval_seconds: float = 60.0) -> None:
    """Periodically persist request counts until cancelled."""
    try:
        while True:
            await asyncio.sleep(interval_seconds)
            save()
    except asyncio.CancelledError:
        return


def increment(path: str) -> None:
    """Increment the counter for a path, capping distinct path cardinality."""
    if path not in _request_counts and len(_request_counts) >= MAX_TRACKED_PATHS:
        _request_counts[OTHER_PATH_BUCKET] += 1
        return
    _request_counts[path] += 1


def reset() -> None:
    """Reset in-memory counters and uptime anchor (primarily for tests)."""
    global _start_time
    _request_counts.clear()
    _start_time = time.time()


def stats_payload() -> dict:
    total_translate = sum(
        v for k, v in _request_counts.items() if k in TRANSLATE_PATHS
    )
    return {
        "uptime_seconds": int(time.time() - _start_time),
        "total_translate_calls": total_translate,
        "requests_by_path": dict(
            sorted(_request_counts.items(), key=lambda x: (-x[1], x[0]))
        ),
    }


def snapshot_for_log() -> dict[str, int]:
    return dict(_request_counts)
