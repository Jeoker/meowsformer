"""
Meowsformer â€” WebSocket Message Schemas
=========================================
Pydantic models for the WebSocket streaming translation protocol.

Includes:
- Client â†’ Server message types (config, stop)
- Server â†’ Client message types (transcription, analysis_preview, result, error)
- TargetTagSet â€” LLM output describing the ideal translated cat vocalisation
- TaggedSampleInfo â€” matched sample details returned to the client
- StreamingTranslationResult â€” final result payload
"""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


# â”€â”€ LLM Target-Tag Output â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class TargetTagSet(BaseModel):
    """LLM outputs: what tags should the ideal *translated* cat sound have?

    The LLM does NOT select a sample â€” it describes the cat vocalisation
    that best expresses the owner's utterance, in multi-dimensional tags.
    The matching engine then finds the best real sample.
    """

    emotion: list[str] = Field(
        default_factory=list,
        description="Desired emotion tags (e.g. ['lonely', 'anxious']).",
    )
    intent: list[str] = Field(
        default_factory=list,
        description="Desired intent tags (e.g. ['seeking_companionship']).",
    )
    acoustic: list[str] = Field(
        default_factory=list,
        description="Desired acoustic tags (e.g. ['prolonged', 'soft', 'falling_tone']).",
    )
    social_context: list[str] = Field(
        default_factory=list,
        description="Desired social context tags (e.g. ['alone_at_home']).",
    )
    reasoning: str = Field(
        default="",
        description="Concise end-user reasoning explaining the tag selection.",
    )


# â”€â”€ Matched Sample Info â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class TaggedSampleInfo(BaseModel):
    """Information about the matched sample returned to the client."""

    sample_id: str = Field(..., description="Sample ID from the registry.")
    breed: str = Field(..., description="Breed of the sample cat.")
    context: str = Field(..., description="Recording context (Food/Isolation/Brushing).")
    tags: dict[str, list[str]] = Field(
        default_factory=dict,
        description="All tags on this sample, keyed by dimension.",
    )
    match_score: float = Field(
        ..., ge=0.0, le=1.0, description="Weighted match score [0, 1]."
    )
    matched_tags: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Tags that overlapped with the target per dimension.",
    )


# â”€â”€ Streaming Translation Result â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class StreamingTranslationResult(BaseModel):
    """Final result payload sent over the WebSocket."""

    transcription: str = Field(..., description="Final transcribed text.")
    target_tags: TargetTagSet = Field(
        ..., description="Target tags the LLM requested."
    )
    selected_sample: TaggedSampleInfo = Field(
        ..., description="The sample that best matched the target tags."
    )
    audio_base64: str = Field(
        ..., description="Base64-encoded WAV of the selected cat sound."
    )
    reasoning: str = Field(
        ..., description="LLM reasoning for the tag selection."
    )


# â”€â”€ WebSocket Protocol Messages â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class WSConfigMessage(BaseModel):
    """Client â†’ Server: optional configuration on connect."""

    type: Literal["config"] = "config"
    breed_preference: Optional[str] = Field(
        default=None,
        description="Optional breed preference (e.g. 'Maine Coon').",
    )


class WSStopMessage(BaseModel):
    """Client â†’ Server: user finished speaking."""

    type: Literal["stop"] = "stop"


class WSTranscriptionMessage(BaseModel):
    """Server â†’ Client: partial or final transcription."""

    type: Literal["transcription"] = "transcription"
    text: str = Field(..., description="Transcription text so far.")
    is_final: bool = Field(
        default=False, description="True if this is the final transcription."
    )


class WSAnalysisPreviewMessage(BaseModel):
    """Server â†’ Client: speculative LLM analysis preview."""

    type: Literal["analysis_preview"] = "analysis_preview"
    emotion: str = Field(..., description="Predicted primary emotion.")
    intent: str = Field(..., description="Predicted primary intent.")


class WSResultMessage(BaseModel):
    """Server â†’ Client: final result with audio."""

    type: Literal["result"] = "result"
    transcription: str
    selected_category: TaggedSampleInfo
    audio_base64: str
    reasoning: str


class WSErrorMessage(BaseModel):
    """Server â†’ Client: error message."""

    type: Literal["error"] = "error"
    detail: str
    code: Optional[str] = None
