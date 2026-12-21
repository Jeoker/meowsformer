"""
Focused tests for app/data/meow_catalog.py (tag taxonomy & rule engine).
"""

from __future__ import annotations

import unittest

from app.data.meow_catalog import (
    TAG_TAXONOMY,
    tag_acoustic,
    tag_breed_voice,
    tag_emotion,
    tag_intent,
    tag_sample_metadata,
    tag_social_context,
)


class TestTagTaxonomy(unittest.TestCase):
    def test_core_dimensions_non_empty_and_unique(self) -> None:
        for dim in ("emotion", "intent", "acoustic", "social_context"):
            tags = TAG_TAXONOMY[dim]
            self.assertGreater(len(tags), 0)
            self.assertEqual(len(tags), len(set(tags)))


class TestEmotionRules(unittest.TestCase):
    def test_food_high_arousal(self) -> None:
        tags = tag_emotion({"context": "Food", "valence": 0.5, "arousal": 0.9})
        self.assertEqual(tags, ["hungry", "eager", "demanding"])

    def test_isolation_distressed_and_agitated(self) -> None:
        tags = tag_emotion({"context": "Isolation", "valence": -0.8, "arousal": 0.7})
        self.assertEqual(set(tags), {"lonely", "anxious", "distressed", "agitated"})

    def test_brushing_positive_calm(self) -> None:
        tags = tag_emotion({"context": "Brushing", "valence": 0.3, "arousal": 0.35})
        self.assertEqual(set(tags), {"content", "relaxed", "calm"})

    def test_brushing_negative(self) -> None:
        tags = tag_emotion({"context": "Brushing", "valence": -0.2, "arousal": 0.5})
        self.assertEqual(tags, ["annoyed"])


class TestIntentAndContextRules(unittest.TestCase):
    def test_intent_by_context(self) -> None:
        self.assertEqual(
            tag_intent({"context": "Food", "valence": 0.5, "arousal": 0.9}),
            ["requesting_food", "demanding_attention"],
        )
        self.assertEqual(
            tag_intent({"context": "Isolation", "valence": -0.8, "arousal": 0.7}),
            ["seeking_companionship", "demanding_attention"],
        )
        self.assertEqual(
            tag_intent({"context": "Brushing", "valence": 0.3, "arousal": 0.45}),
            ["expressing_comfort", "greeting"],
        )
        self.assertEqual(
            tag_intent({"context": "Brushing", "valence": -0.1, "arousal": 0.5}),
            ["protesting"],
        )

    def test_social_context_and_breed_voice(self) -> None:
        self.assertEqual(
            tag_social_context({"context": "Food"}),
            ["feeding_time", "near_owner"],
        )
        self.assertEqual(
            tag_social_context({"context": "Isolation"}),
            ["alone_at_home", "separation"],
        )
        self.assertEqual(
            tag_social_context({"context": "Brushing"}),
            ["being_petted", "physical_contact", "near_owner"],
        )
        self.assertEqual(tag_breed_voice({"breed": "Maine Coon"}), ["deep_voice"])
        self.assertEqual(
            tag_breed_voice({"breed": "European Shorthair"}), ["bright_voice"]
        )
        self.assertEqual(tag_breed_voice({"breed": "Unknown"}), [])

    def test_tag_sample_metadata_combines_dimensions(self) -> None:
        meta = tag_sample_metadata(
            {
                "context": "Food",
                "valence": 0.5,
                "arousal": 0.9,
                "breed": "Maine Coon",
            }
        )
        self.assertEqual(
            set(meta.keys()),
            {"emotion", "intent", "social_context", "breed_voice"},
        )
        self.assertIn("hungry", meta["emotion"])
        self.assertIn("requesting_food", meta["intent"])


class TestAcousticRules(unittest.TestCase):
    def test_high_short_loud_rising_trembling(self) -> None:
        tags = tag_acoustic(
            {
                "median_f0": 720.0,
                "duration": 0.3,
                "rms_percentile": "high",
                "f0_slope": 12.5,
                "f0_std": 95.0,
            }
        )
        self.assertEqual(
            tags,
            ["high_pitch", "short_burst", "loud", "rising_tone", "trembling"],
        )

    def test_low_prolonged_soft_falling(self) -> None:
        tags = tag_acoustic(
            {
                "median_f0": 280.0,
                "duration": 2.1,
                "rms_percentile": "low",
                "f0_slope": -5.0,
                "f0_std": 20.0,
            }
        )
        self.assertEqual(
            tags,
            ["low_pitch", "prolonged", "soft", "falling_tone"],
        )

    def test_mid_defaults_and_missing_pitch(self) -> None:
        tags = tag_acoustic({"median_f0": 500.0, "duration": 1.0})
        self.assertEqual(tags, ["mid_pitch", "medium_length"])

        no_pitch = tag_acoustic({"duration": 0.2})
        self.assertEqual(no_pitch, ["short_burst"])


if __name__ == "__main__":
    unittest.main()
