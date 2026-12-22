"""
Meowsformer — Multi-dimensional Tag Matching Engine
=====================================================
Loads ``tagged_samples.json`` at startup, scores every sample against a
``TargetTagSet`` by weighted per-dimension target coverage, and picks one
sample among the near-best candidates with cat diversity and
connection-level recency.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from loguru import logger
from pydantic import BaseModel, Field

from app.schemas.ws_messages import TargetTagSet

ASSETS_DIR = Path(__file__).resolve().parent.parent.parent / "assets"
TAGGED_SAMPLES_PATH = ASSETS_DIR / "audio_db" / "tagged_samples.json"

DIMENSION_WEIGHTS: dict[str, float] = {
    "emotion": 1 / 3,
    "intent": 1 / 3,
    "acoustic": 1 / 6,
    "social_context": 1 / 6,
}

BREED_BOOST = 0.05

# Kept below BREED_BOOST so a breed preference decides exact base-score ties.
# From a base score of 0.96 up, the clamp at 1.0 shrinks the boost below the
# margin, so a preferred and a non-preferred sample both stay candidates.
SELECTION_MARGIN = 0.04
RECENT_WINDOW = 4

_TIE_EPS = 1e-9
_default_rng = random.Random()


class TaggedSample(BaseModel):
    """A single audio sample with multi-dimensional tags."""

    id: str
    file_path: str
    breed: str
    valence: float
    arousal: float
    context: str
    tags: dict[str, list[str]] = Field(default_factory=dict)
    # Dataset-prefixed, e.g. ``catmeows:ANI01``; tools.build_tags.dataset_cat_id
    # defines the format.
    cat_id: Optional[str] = None


class MatchResult(BaseModel):
    """Result of matching a sample against target tags."""

    sample: TaggedSample
    score: float
    matched_tags: dict[str, list[str]] = Field(default_factory=dict)

_samples: list[TaggedSample] = []
_loaded: bool = False


def load_tagged_samples(force_reload: bool = False) -> list[TaggedSample]:
    """Load tagged samples from disk into memory.

    Called once at startup. Returns the loaded sample list.
    """
    global _samples, _loaded

    if _loaded and not force_reload:
        return _samples

    if not TAGGED_SAMPLES_PATH.exists():
        logger.warning(
            "tagged_samples.json not found at {}. "
            "Run `python -m tools.build_tags` first.",
            TAGGED_SAMPLES_PATH,
        )
        _samples = []
        _loaded = True
        return _samples

    with open(TAGGED_SAMPLES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_samples = data.get("samples", [])
    _samples = [TaggedSample(**s) for s in raw_samples]
    _loaded = True
    logger.info("Loaded {} tagged samples from {}", len(_samples), TAGGED_SAMPLES_PATH)
    return _samples


def get_samples() -> list[TaggedSample]:
    """Get the loaded samples (auto-loads if needed)."""
    if not _loaded:
        load_tagged_samples()
    return _samples


def sample_cat_id(sample: TaggedSample) -> str:
    """Cat identity: the ``cat_id`` field, else the second ``_`` segment of the ID.

    Parsing the sample ID is a temporary fallback for records without
    ``cat_id``. It stays until a planned library reading module, which does
    not exist yet, supplies cat identity.
    """
    if sample.cat_id:
        return sample.cat_id
    parts = sample.id.split("_")
    return parts[1] if len(parts) > 1 else sample.id


def library_tag_counts(
    samples: Sequence[TaggedSample],
) -> dict[str, dict[str, int]]:
    """Per scored dimension, how many samples carry each tag."""
    counts: dict[str, dict[str, int]] = {dim: {} for dim in DIMENSION_WEIGHTS}
    for sample in samples:
        for dim, dim_counts in counts.items():
            for tag in set(sample.tags.get(dim, [])):
                dim_counts[tag] = dim_counts.get(tag, 0) + 1
    return counts


def restrict_to_library(
    target_tags: TargetTagSet, samples: Sequence[TaggedSample]
) -> TargetTagSet:
    """Drop target tags that no loaded sample carries (unknown or zero-frequency)."""
    counts = library_tag_counts(samples)
    kept = {
        dim: [t for t in getattr(target_tags, dim) if t in counts[dim]]
        for dim in DIMENSION_WEIGHTS
    }
    return target_tags.model_copy(update=kept)


def score_sample(
    target_tags: TargetTagSet, sample: TaggedSample
) -> tuple[float, dict[str, list[str]]]:
    """Compute the weighted share of target tags the sample covers.

    Per dimension the similarity is |target ∩ sample| / |target|, so a sample is
    not penalised for carrying additional tags. Dimensions with empty target
    tags are skipped and remaining weights are normalized so scores stay on
    [0.0, 1.0].

    Returns
    -------
    tuple[float, dict]
        (normalized_score, matched_tags_per_dimension)
    """
    weighted_sum = 0.0
    active_weight = 0.0
    matched: dict[str, list[str]] = {}

    for dim, weight in DIMENSION_WEIGHTS.items():
        target = set(getattr(target_tags, dim, []))
        if not target:
            continue

        active_weight += weight
        overlap = target & set(sample.tags.get(dim, []))
        weighted_sum += weight * len(overlap) / len(target)
        if overlap:
            matched[dim] = sorted(overlap)

    if active_weight <= 0.0:
        return 0.0, matched

    score = min(1.0, max(0.0, weighted_sum / active_weight))
    return score, matched


def find_best_match(
    target_tags: TargetTagSet,
    breed_preference: Optional[str] = None,
    top_k: Optional[int] = 1,
) -> list[MatchResult]:
    """Rank all samples for the given target tags.

    Parameters
    ----------
    target_tags : TargetTagSet
        LLM-generated target tag set; tags absent from the loaded library are
        dropped before scoring.
    breed_preference : str | None
        Optional breed preference for a small score boost (clamped to 1.0).
    top_k : int | None
        Number of top matches to return; ``None`` returns the full ranking.

    Returns
    -------
    list[MatchResult]
        Matches sorted by score descending, then sample ID ascending. The
        order among equal scores is only a stable listing; ``pick_match``
        makes the actual choice.
    """
    samples = get_samples()
    if not samples:
        logger.warning("No tagged samples loaded — cannot match.")
        return []

    target_tags = restrict_to_library(target_tags, samples)
    results: list[MatchResult] = []

    for sample in samples:
        score, matched_tags = score_sample(target_tags, sample)

        if breed_preference and sample.breed == breed_preference:
            score = min(1.0, score + BREED_BOOST)

        results.append(
            MatchResult(
                sample=sample,
                score=score,
                matched_tags=matched_tags,
            )
        )

    results.sort(key=lambda r: (-r.score, r.sample.id))

    return results if top_k is None else results[:top_k]


def pick_match(
    ranked: Sequence[MatchResult],
    *,
    recent_ids: Sequence[str] = (),
    rng: Optional[random.Random] = None,
    margin: float = SELECTION_MARGIN,
) -> Optional[MatchResult]:
    """Choose one sample among those within ``margin`` of the best score.

    Recently returned samples are skipped while any other candidate remains.
    Each cat is then represented by its best-scoring candidate (ties broken at
    random) and the final pick is uniform over cats. If every candidate was
    returned recently, the least recently returned one is used.

    The same input can therefore return different samples; the owner has
    confirmed this behaviour. The user-facing text in ``HowItWorks.vue`` and
    ``AboutPage.vue`` describes it, so a change to the selection must update
    that text in the same commit.
    """
    if not ranked:
        return None
    rng = rng or _default_rng

    best = max(r.score for r in ranked)
    eligible = [r for r in ranked if r.score >= best - margin - _TIE_EPS]

    fresh = [r for r in eligible if r.sample.id not in recent_ids]
    if not fresh:
        last_seen = {sample_id: i for i, sample_id in enumerate(recent_ids)}
        return min(eligible, key=lambda r: last_seen[r.sample.id])

    by_cat: dict[str, list[MatchResult]] = {}
    for r in fresh:
        by_cat.setdefault(sample_cat_id(r.sample), []).append(r)

    representatives = []
    for cat_candidates in by_cat.values():
        cat_best = max(r.score for r in cat_candidates)
        top = [r for r in cat_candidates if r.score >= cat_best - _TIE_EPS]
        representatives.append(rng.choice(top))

    return rng.choice(representatives)
