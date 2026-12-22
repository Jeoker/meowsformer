"""
Meowsformer — Sound Selection Service
=======================================
LLM-based target-tag generation + speculative execution.

Key design:
- LLM does NOT select a sample. It outputs a ``TargetTagSet`` describing
  the cat vocalisation that best **translates** the owner's utterance.
- The matching engine (``sample_matcher``) finds the best real sample.
- Speculative execution: LLM calls fire on rolling partial transcriptions;
  if the final text is similar, the cached result is reused immediately.
"""

from __future__ import annotations

import asyncio
import base64
import random
from collections import deque
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import instructor
from loguru import logger

from app.core.api_client import get_async_instructor_client
from app.core.config import settings
from app.schemas.ws_messages import (
    StreamingTranslationResult,
    TaggedSampleInfo,
    TargetTagSet,
)
from app.services.sample_matcher import (
    DIMENSION_WEIGHTS,
    find_best_match,
    get_samples,
    library_tag_counts,
    pick_match,
)

ASSETS_DIR = Path(__file__).resolve().parent.parent.parent / "assets"
MAX_PICK_ATTEMPTS = 5

_client: Optional[instructor.AsyncInstructor] = None


def _get_client() -> instructor.AsyncInstructor:
    global _client
    if _client is None:
        _client = get_async_instructor_client()
    return _client

_SYSTEM_PROMPT_TEMPLATE = """You are a cat bioacoustics specialist and translation analyst.
Translate the owner's transcribed words into the multidimensional traits a cat
vocalisation would need to express a similar core emotion and communicative
intent. This is semantic translation, not a prediction of how a cat would react.

Return target tags for an equivalent feline expression. Valid tags are:

**emotion**: {emotion_tags}

**intent**: {intent_tags}

**acoustic**: {acoustic_tags}

**social_context**: {social_context_tags}

Rules:
1. Choose 1–3 of the most relevant tags for each applicable dimension.
2. For acoustic tags, infer a plausible pitch, duration, energy, and contour.
3. Write the reasoning field in concise, natural English for an end user.
4. Preserve the owner's central emotion and intent while keeping the proposed
   vocal character plausible within feline social signalling.
"""


def _system_prompt() -> str:
    """System prompt listing only tags that occur in the loaded sample library."""
    vocabulary = library_tag_counts(get_samples())
    return _SYSTEM_PROMPT_TEMPLATE.format(
        **{
            f"{dim}_tags": ", ".join(sorted(vocabulary[dim]))
            for dim in DIMENSION_WEIGHTS
        }
    )

_FALLBACK_REASONING = (
    "Language analysis is temporarily unavailable, so a calm default match was selected."
)


async def generate_target_tags(
    text: str,
    *,
    allow_fallback: bool = True,
) -> TargetTagSet:
    """Call LLM to generate target tags for the given transcription.

    When ``allow_fallback`` is False (used for speculative background runs),
    upstream errors propagate so callers do not cache or preview synthetic tags.
    """
    client = _get_client()

    user_prompt = (
        f'Owner transcript: "{text}"\n\n'
        "Perform the semantic translation and return the target tags."
    )

    try:
        response = await client.chat.completions.create(
            model=settings.LLM_MODEL,
            response_model=TargetTagSet,
            messages=[
                {"role": "system", "content": _system_prompt()},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
        )
        logger.debug(
            "LLM target tags per dimension: {}",
            {dim: len(getattr(response, dim)) for dim in DIMENSION_WEIGHTS},
        )
        return response
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.error("LLM target-tag generation failed: {}", type(e).__name__)
        if not allow_fallback:
            raise
        return TargetTagSet(
            emotion=["calm"],
            intent=["expressing_comfort"],
            acoustic=["mid_pitch", "medium_length"],
            social_context=["near_owner"],
            reasoning=_FALLBACK_REASONING,
        )


class SpeculativeCache:
    """Caches a speculative LLM result tied to the text it was based on."""

    def __init__(self) -> None:
        self.cached_text: Optional[str] = None
        self.cached_tags: Optional[TargetTagSet] = None

    def store(self, text: str, tags: TargetTagSet) -> None:
        self.cached_text = text
        self.cached_tags = tags

    @staticmethod
    def texts_similar(
        candidate_text: Optional[str],
        final_text: str,
        threshold: float = 0.7,
    ) -> bool:
        """Check if two transcripts are similar enough to share target tags."""
        if not candidate_text:
            return False
        ratio = SequenceMatcher(None, candidate_text, final_text).ratio()
        logger.debug(
            "Text similarity: {:.2f} (threshold: {:.2f})",
            ratio,
            threshold,
        )
        return ratio >= threshold

    def is_similar(self, final_text: str, threshold: float = 0.7) -> bool:
        """Check if the final text is similar enough to reuse the cache."""
        if self.cached_text is None or self.cached_tags is None:
            return False
        return self.texts_similar(self.cached_text, final_text, threshold=threshold)

    def get(self) -> Optional[TargetTagSet]:
        return self.cached_tags

    def clear(self) -> None:
        self.cached_text = None
        self.cached_tags = None


def _encode_wav_base64(wav_path: Path) -> str:
    """Read a WAV file and return it as base64."""
    with open(wav_path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


async def select_and_encode(
    target_tags: TargetTagSet,
    breed_preference: Optional[str] = None,
    recent_ids: Optional[deque[str]] = None,
    rng: Optional[random.Random] = None,
) -> Optional[StreamingTranslationResult]:
    """Score all samples, pick one near-best available WAV, and encode as base64.

    The selection margin applies to samples whose audio is available: a pick
    whose WAV is missing is dropped and the pick repeated, up to
    ``MAX_PICK_ATTEMPTS`` times. ``recent_ids`` is the caller's per-connection
    history; the chosen sample ID is appended to it.
    """
    candidates = find_best_match(
        target_tags=target_tags,
        breed_preference=breed_preference,
        top_k=None,
    )

    if not candidates:
        logger.warning("No match found for target tags")
        return None

    history = recent_ids if recent_ids is not None else ()
    best = None
    skipped = 0
    while candidates and skipped < MAX_PICK_ATTEMPTS:
        pick = pick_match(candidates, recent_ids=history, rng=rng)
        if (ASSETS_DIR / pick.sample.file_path).exists():
            best = pick
            break
        skipped += 1
        candidates = [c for c in candidates if c is not pick]

    if skipped:
        logger.warning(
            "Skipped {} picked sample(s) with missing WAV files{}",
            skipped,
            "" if best else "; no audio found for this request",
        )
    if best is None:
        return None

    sample = best.sample
    audio_b64 = await asyncio.to_thread(_encode_wav_base64, ASSETS_DIR / sample.file_path)
    if recent_ids is not None:
        recent_ids.append(sample.id)
    return StreamingTranslationResult(
        transcription="",  # Filled by the caller
        target_tags=target_tags,
        selected_sample=TaggedSampleInfo(
            sample_id=sample.id,
            breed=sample.breed,
            context=sample.context,
            tags=sample.tags,
            match_score=round(min(1.0, max(0.0, best.score)), 4),
            matched_tags=best.matched_tags,
        ),
        audio_base64=audio_b64,
        reasoning=target_tags.reasoning,
    )
