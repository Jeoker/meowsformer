"""
Meowsformer â€” Multi-dimensional Tag Matching Engine
=====================================================
Loads ``tagged_samples.json`` at startup and provides normalized weighted
Jaccard scoring across 4 semantic/acoustic dimensions to find the best real
cat vocalisation sample for a given ``TargetTagSet``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from loguru import logger
from pydantic import BaseModel, Field

from app.schemas.ws_messages import TargetTagSet

# â”€â”€ Paths â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

ASSETS_DIR = Path(__file__).resolve().parent.parent.parent / "assets"
TAGGED_SAMPLES_PATH = ASSETS_DIR / "audio_db" / "tagged_samples.json"

# â”€â”€ Dimension weights (renormalized to sum to 1.0) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

DIMENSION_WEIGHTS: dict[str, float] = {
    "emotion": 1 / 3,
    "intent": 1 / 3,
    "acoustic": 1 / 6,
    "social_context": 1 / 6,
}

# Breed preference boost (clamped to <= 1.0)
BREED_BOOST = 0.05


# â”€â”€ Data models â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class TaggedSample(BaseModel):
    """A single audio sample with multi-dimensional tags."""

    id: str
    file_path: str
    breed: str
    valence: float
    arousal: float
    context: str
    tags: dict[str, list[str]] = Field(default_factory=dict)


class MatchResult(BaseModel):
    """Result of matching a sample against target tags."""

    sample: TaggedSample
    score: float
    matched_tags: dict[str, list[str]] = Field(default_factory=dict)


# â”€â”€ In-memory sample store â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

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


# â”€â”€ Scoring â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def score_sample(
    target_tags: TargetTagSet, sample: TaggedSample
) -> tuple[float, dict[str, list[str]]]:
    """Compute normalized weighted Jaccard overlap score across active dimensions.

    Dimensions with empty target tags are skipped and remaining weights are
    normalized so scores stay on [0.0, 1.0].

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
        sample_tags = set(sample.tags.get(dim, []))
        overlap = target & sample_tags
        union = target | sample_tags
        jaccard = len(overlap) / len(union) if union else 0.0

        weighted_sum += weight * jaccard
        if overlap:
            matched[dim] = sorted(overlap)

    if active_weight <= 0.0:
        return 0.0, matched

    score = min(1.0, max(0.0, weighted_sum / active_weight))
    return score, matched


def find_best_match(
    target_tags: TargetTagSet,
    breed_preference: Optional[str] = None,
    top_k: int = 1,
) -> list[MatchResult]:
    """Find the best-matching samples for the given target tags.

    Parameters
    ----------
    target_tags : TargetTagSet
        LLM-generated target tag set.
    breed_preference : str | None
        Optional breed preference for a small score boost (clamped to 1.0).
    top_k : int
        Number of top matches to return.

    Returns
    -------
    list[MatchResult]
        Top-K matches sorted by score descending, then sample ID ascending.
    """
    samples = get_samples()
    if not samples:
        logger.warning("No tagged samples loaded â€” cannot match.")
        return []

    results: list[MatchResult] = []

    for sample in samples:
        score, matched_tags = score_sample(target_tags, sample)

        # Apply breed preference boost and clamp to [0.0, 1.0]
        if breed_preference and sample.breed == breed_preference:
            score = min(1.0, score + BREED_BOOST)

        results.append(
            MatchResult(
                sample=sample,
                score=score,
                matched_tags=matched_tags,
            )
        )

    # Sort by score descending, then by sample id for determinism
    results.sort(key=lambda r: (-r.score, r.sample.id))

    return results[:top_k]
