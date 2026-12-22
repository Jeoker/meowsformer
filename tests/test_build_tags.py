"""
Tests for tools.build_tags (offline, metadata-only builds).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tools.build_tags as build_tags


def _registry_record(**overrides) -> dict:
    record = {
        "id": "F_CAN01_EU_FN_GIA01_101",
        "dataset": "catmeows",
        "file_path": "raw_data/catmeows/dataset/F_CAN01_EU_FN_GIA01_101.wav",
        "filename": "F_CAN01_EU_FN_GIA01_101.wav",
        "context_code": "F",
        "context": "Food",
        "cat_id": "CAN01",
        "breed_code": "EU",
        "breed": "European Shorthair",
        "valence": 0.5,
        "arousal": 0.9,
    }
    record.update(overrides)
    return record


class TestBuildSkipAudio(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.registry_path = self.tmp / "registry.json"
        self.output_path = self.tmp / "out" / "tagged_samples.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self, samples: list[dict]) -> None:
        self.registry_path.write_text(
            json.dumps({"samples": samples}), encoding="utf-8"
        )
        with (
            patch.object(build_tags, "REGISTRY_PATH", self.registry_path),
            patch.object(build_tags, "OUTPUT_PATH", self.output_path),
        ):
            build_tags.build(skip_audio=True)

    def test_writes_prefixed_cat_id_and_rejects_missing_cat_id(self) -> None:
        self._build([_registry_record()])
        output = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(output["total_samples"], 1)
        self.assertEqual(output["samples"][0]["cat_id"], "catmeows:CAN01")

        self.output_path.unlink()
        record = _registry_record()
        del record["cat_id"]
        with self.assertRaisesRegex(ValueError, "F_CAN01_EU_FN_GIA01_101"):
            self._build([record])
        self.assertFalse(self.output_path.exists())

if __name__ == "__main__":
    unittest.main()
