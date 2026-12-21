"""
Focused tests for app/services/sample_matcher.py.
"""

from __future__ import annotations

import random
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import app.services.sample_matcher as matcher
from app.schemas.ws_messages import TargetTagSet
from app.services.sample_matcher import (
    BREED_BOOST,
    DIMENSION_WEIGHTS,
    MatchResult,
    SELECTION_MARGIN,
    TaggedSample,
    find_best_match,
    library_tag_counts,
    load_tagged_samples,
    pick_match,
    score_sample,
)
from tests.shared_params import BREED_ALT, BREED_DEFAULT


def _sample(
    sample_id: str,
    breed: str = BREED_DEFAULT,
    tags: dict[str, list[str]] | None = None,
    cat_id: str | None = None,
) -> TaggedSample:
    return TaggedSample(
        id=sample_id,
        cat_id=cat_id,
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

    def test_weighted_target_coverage(self) -> None:
        target = TargetTagSet(
            emotion=["hungry", "eager"],  # coverage 1/2
            intent=["requesting_food"],  # coverage 1.0
            acoustic=["low_pitch"],  # coverage 0.0
            social_context=["feeding_time"],  # coverage 1.0
        )
        score, matched = score_sample(target, _sample("s1"))
        expected = (1 / 3) * 0.5 + (1 / 3) * 1.0 + (1 / 6) * 0.0 + (1 / 6) * 1.0
        self.assertAlmostEqual(score, expected, places=6)
        self.assertEqual(matched["emotion"], ["hungry"])
        self.assertNotIn("acoustic", matched)

    def test_extra_sample_tags_are_not_penalised(self) -> None:
        target = TargetTagSet(emotion=["lonely", "calm"])
        many = _sample("many", tags={"emotion": ["lonely", "anxious", "distressed", "agitated"]})
        few = _sample("few", tags={"emotion": ["calm"]})
        self.assertAlmostEqual(score_sample(target, many)[0], 0.5, places=6)
        self.assertAlmostEqual(score_sample(target, few)[0], 0.5, places=6)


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
        s_eager = _sample("c_eager", breed=BREED_ALT, tags={"emotion": ["eager"]})
        with patch.object(matcher, "get_samples", return_value=[s_eu, s_mc, s_eager]):
            results = find_best_match(target, breed_preference=BREED_DEFAULT, top_k=2)

        self.assertEqual(results[0].sample.id, "b_mc")
        self.assertAlmostEqual(results[0].score, 0.5 + BREED_BOOST, places=6)
        self.assertAlmostEqual(results[1].score, 0.5, places=6)

    def test_target_tags_absent_from_library_are_dropped(self) -> None:
        clean = TargetTagSet(emotion=["hungry"], acoustic=["high_pitch"])
        noisy = TargetTagSet(
            emotion=["hungry", "reassured"],
            acoustic=["high_pitch", "short_burst"],
        )
        with patch.object(matcher, "get_samples", return_value=[_sample("s1")]):
            clean_score = find_best_match(clean)[0].score
            noisy_score = find_best_match(noisy)[0].score
        self.assertAlmostEqual(clean_score, 1.0, places=6)
        self.assertAlmostEqual(noisy_score, clean_score, places=6)

    def test_empty_sample_store_returns_empty_list(self) -> None:
        with patch.object(matcher, "get_samples", return_value=[]):
            self.assertEqual(find_best_match(TargetTagSet(emotion=["hungry"])), [])


def _ranked(*items: tuple[TaggedSample, float]) -> list[MatchResult]:
    return [MatchResult(sample=sample, score=score) for sample, score in items]


class TestPickMatch(unittest.TestCase):
    def test_exact_ties_are_spread_across_samples(self) -> None:
        ranked = _ranked(*[(_sample(f"X_CAT{i}_{i}"), 0.8) for i in range(6)])
        picks = Counter(
            pick_match(ranked, rng=random.Random(seed)).sample.id for seed in range(50)
        )
        self.assertGreaterEqual(len(picks), 5)
        self.assertLessEqual(picks["X_CAT0_0"], 25)

    def test_candidates_outside_margin_are_never_picked(self) -> None:
        ranked = _ranked(
            (_sample("X_A_1"), 0.9),
            (_sample("X_B_1"), 0.9 - SELECTION_MARGIN - 0.01),
        )
        picks = {pick_match(ranked, rng=random.Random(s)).sample.id for s in range(30)}
        self.assertEqual(picks, {"X_A_1"})

    def test_one_candidate_per_cat_before_sampling(self) -> None:
        cat_best = (_sample("X_S0_1", cat_id="A"), 0.9)
        same_cat_lower = [
            (_sample(f"X_S{i}_1", cat_id="A"), 0.9 - SELECTION_MARGIN / 4)
            for i in range(1, 5)
        ]
        other_cat = (_sample("X_B_1", cat_id="B"), 0.9 - SELECTION_MARGIN / 2)
        ranked = _ranked(cat_best, *same_cat_lower, other_cat)
        picks = Counter(
            pick_match(ranked, rng=random.Random(seed)).sample.id for seed in range(200)
        )
        self.assertGreaterEqual(picks["X_B_1"], 70)
        self.assertEqual(set(picks), {"X_S0_1", "X_B_1"})

    def test_cat_identity_falls_back_to_cat_segment_of_id(self) -> None:
        same_owner = [
            (_sample(f"B_AAA01_MC_FN_OWN01_{i}0{i}"), 0.9) for i in range(1, 6)
        ]
        other_cat = (_sample("B_BBB01_MC_FN_OWN01_101"), 0.9)
        ranked = _ranked(*same_owner, other_cat)
        picks = Counter(
            pick_match(ranked, rng=random.Random(seed)).sample.id for seed in range(200)
        )
        self.assertGreaterEqual(picks["B_BBB01_MC_FN_OWN01_101"], 70)

    def test_recent_samples_are_skipped_then_least_recent_reused(self) -> None:
        ranked = _ranked((_sample("X_A_1"), 0.9), (_sample("X_B_1"), 0.9))
        rng = random.Random(0)
        self.assertEqual(
            pick_match(ranked, recent_ids=["X_A_1"], rng=rng).sample.id, "X_B_1"
        )
        self.assertEqual(
            pick_match(ranked, recent_ids=["X_B_1", "X_A_1"], rng=rng).sample.id,
            "X_B_1",
        )


class TestRealLibrary(unittest.TestCase):
    """Runs against whatever ``tagged_samples.json`` currently holds."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = load_tagged_samples(force_reload=True)

    @classmethod
    def tearDownClass(cls) -> None:
        matcher._samples = []
        matcher._loaded = False

    def test_reachability_across_random_valid_targets(self) -> None:
        vocab = {dim: sorted(c) for dim, c in library_tag_counts(self.samples).items()}
        rng = random.Random(0)
        queries = 2000
        picks_per_query = 10
        hits: Counter[str] = Counter()
        for _ in range(queries):
            target = TargetTagSet(
                **{
                    dim: rng.sample(tags, rng.randint(1, min(3, len(tags))))
                    for dim, tags in vocab.items()
                    if tags
                }
            )
            ranked = find_best_match(target, top_k=None)
            for _ in range(picks_per_query):
                hits[pick_match(ranked, rng=rng).sample.id] += 1

        self.assertGreaterEqual(len(hits), 0.9 * len(self.samples))
        top10_share = sum(n for _, n in hits.most_common(10)) / (queries * picks_per_query)
        self.assertLessEqual(top10_share, 0.20)

    def test_context_specific_targets_rank_that_context_first(self) -> None:
        by_context: dict[str, Counter[tuple[str, str]]] = {}
        for sample in self.samples:
            counter = by_context.setdefault(sample.context, Counter())
            for dim in DIMENSION_WEIGHTS:
                counter.update((dim, tag) for tag in sample.tags.get(dim, []))
        for context, counter in by_context.items():
            others = [c for ctx, c in by_context.items() if ctx != context]
            target: dict[str, list[str]] = {}
            for (dim, tag), _ in counter.most_common():
                if dim not in target and all((dim, tag) not in o for o in others):
                    target[dim] = [tag]
            if not target:
                continue
            with self.subTest(context=context):
                ranked = find_best_match(TargetTagSet(**target), top_k=None)
                self.assertEqual(ranked[0].sample.context, context)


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
