"""
Focused tests for app/services/sample_matcher.py.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import app.services.sample_matcher as matcher
from app.schemas.ws_messages import TargetTagSet
from app.services.sample_matcher import (
    BREED_BOOST,
    DIMENSION_WEIGHTS,
    TaggedSample,
    find_best_match,
    load_tagged_samples,
    score_sample,
)
from tests.shared_params import BREED_ALT, BREED_DEFAULT


def _sample(
    sample_id: str,
    breed: str = BREED_DEFAULT,
    tags: dict[str, list[str]] | None = None,
) -> TaggedSample:
    return TaggedSample(
        id=sample_id,
        file_path=f"raw_data/catmeows/dataset/{sample_id}.wav",
        breed=breed,
        valence=0.5,
        arousal=0.8,
        context="Food",
        tags=tags
        or {
            "emotion": ["hungry"],
            "intent": ["requesting_food"],
            "acoustic": ["high_pitch"],
            "social_context": ["feeding_time"],
            "breed_voice": ["deep_voice"],
        },
    )


class TestDimensionWeights(unittest.TestCase):
    def test_breed_voice_removed_and_weights_sum_to_one(self) -> None:
        self.assertNotIn("breed_voice", DIMENSION_WEIGHTS)
        self.assertEqual(
            set(DIMENSION_WEIGHTS.keys()),
            {"emotion", "intent", "acoustic", "social_context"},
        )
        self.assertAlmostEqual(sum(DIMENSION_WEIGHTS.values()), 1.0, places=9)
        self.assertAlmostEqual(BREED_BOOST, 0.05)


class TestScoreSample(unittest.TestCase):
    def test_exact_match_scores_one(self) -> None:
        target = TargetTagSet(
            emotion=["hungry"],
            intent=["requesting_food"],
            acoustic=["high_pitch"],
            social_context=["feeding_time"],
        )
        score, matched = score_sample(target, _sample("s1"))
        self.assertAlmostEqual(score, 1.0, places=6)
        self.assertEqual(
            matched,
            {
                "emotion": ["hungry"],
                "intent": ["requesting_food"],
                "acoustic": ["high_pitch"],
                "social_context": ["feeding_time"],
            },
        )

    def test_partial_dimensions_are_normalized(self) -> None:
        target = TargetTagSet(emotion=["hungry"], intent=["requesting_food"])
        score, matched = score_sample(target, _sample("s1"))
        self.assertAlmostEqual(score, 1.0, places=6)
        self.assertEqual(set(matched.keys()), {"emotion", "intent"})

    def test_empty_target_scores_zero(self) -> None:
        score, matched = score_sample(TargetTagSet(), _sample("s1"))
        self.assertEqual(score, 0.0)
        self.assertEqual(matched, {})

    def test_weighted_jaccard_overlap(self) -> None:
        target = TargetTagSet(
            emotion=["hungry", "eager"],  # jaccard 1/2
            intent=["requesting_food"],  # jaccard 1.0
            acoustic=["low_pitch"],  # jaccard 0.0
            social_context=["feeding_time"],  # jaccard 1.0
        )
        score, matched = score_sample(target, _sample("s1"))
        expected = (1 / 3) * 0.5 + (1 / 3) * 1.0 + (1 / 6) * 0.0 + (1 / 6) * 1.0
        self.assertAlmostEqual(score, expected, places=6)
        self.assertEqual(matched["emotion"], ["hungry"])
        self.assertNotIn("acoustic", matched)


class TestFindBestMatch(unittest.TestCase):
    def test_breed_boost_applied_and_clamped_to_one(self) -> None:
        target = TargetTagSet(
            emotion=["hungry"],
            intent=["requesting_food"],
            acoustic=["high_pitch"],
            social_context=["feeding_time"],
        )
        perfect_mc = _sample("a_mc", breed=BREED_DEFAULT)
        with patch.object(matcher, "get_samples", return_value=[perfect_mc]):
            results = find_best_match(target, breed_preference=BREED_DEFAULT, top_k=1)
        self.assertEqual(len(results), 1)
        self.assertLessEqual(results[0].score, 1.0)
        self.assertAlmostEqual(results[0].score, 1.0, places=6)

    def test_breed_boost_breaks_partial_tie(self) -> None:
        target = TargetTagSet(emotion=["hungry", "eager"])  # base score 0.5 for both
        s_eu = _sample("a_eu", breed=BREED_ALT)
        s_mc = _sample("b_mc", breed=BREED_DEFAULT)
        with patch.object(matcher, "get_samples", return_value=[s_eu, s_mc]):
            results = find_best_match(target, breed_preference=BREED_DEFAULT, top_k=2)

        self.assertEqual(results[0].sample.id, "b_mc")
        self.assertAlmostEqual(results[0].score, 0.5 + BREED_BOOST, places=6)
        self.assertAlmostEqual(results[1].score, 0.5, places=6)

    def test_deterministic_tie_break_by_sample_id(self) -> None:
        target = TargetTagSet(emotion=["hungry"])
        s2 = _sample("cat_002", breed=BREED_DEFAULT)
        s1 = _sample("cat_001", breed=BREED_DEFAULT)
        with patch.object(matcher, "get_samples", return_value=[s2, s1]):
            results = find_best_match(target, top_k=2)
        self.assertEqual([r.sample.id for r in results], ["cat_001", "cat_002"])

    def test_empty_sample_store_returns_empty_list(self) -> None:
        with patch.object(matcher, "get_samples", return_value=[]):
            self.assertEqual(find_best_match(TargetTagSet(emotion=["hungry"])), [])


class TestLoadTaggedSamples(unittest.TestCase):
    def tearDown(self) -> None:
        matcher._samples = []
        matcher._loaded = False

    def test_loads_real_catalog_file(self) -> None:
        samples = load_tagged_samples(force_reload=True)
        self.assertGreater(len(samples), 0)
        self.assertTrue(all(s.id and s.file_path for s in samples))

    def test_missing_catalog_returns_empty_list(self) -> None:
        with patch.object(
            matcher,
            "TAGGED_SAMPLES_PATH",
            Path("/nonexistent/meowsformer/tagged_samples.json"),
        ):
            samples = load_tagged_samples(force_reload=True)
        self.assertEqual(samples, [])


if __name__ == "__main__":
    unittest.main()
