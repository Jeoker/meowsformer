"""
Shared test parameter constants for the Meowsformer test suite.
Pure values only — no logic, no app imports.
"""

from __future__ import annotations

MODEL_OPENAI_DEFAULT = "gpt-4o"
SAMPLE_ID_PRIMARY = "cat_001"
SAMPLE_ID_SECONDARY = "cat_042"
AUDIO_B64_STUB = "AAAA"
DUMMY_PCM_BYTES = b"\x00\x00" * 1600  # 3200 bytes (0.1s @ 16kHz 16-bit mono)
WS_PATH = "/ws/translate"
BREED_DEFAULT = "Maine Coon"
BREED_ALT = "European Shorthair"
