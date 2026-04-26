from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class MatchRequest(BaseModel):
    """Resume and job description as plain text."""

    resume: str = Field(
        ...,
        min_length=1,
        max_length=200_000,
        description="Full resume or CV text.",
    )
    job_description: str = Field(
        ...,
        min_length=1,
        max_length=200_000,
        description="Job posting or role description.",
    )

    @field_validator("resume", "job_description")
    @classmethod
    def strip_and_nonempty(cls, v: str) -> str:
        s = " ".join(v.split())
        if not s:
            raise ValueError("Text must not be empty or whitespace only.")
        return s


class MatchResponse(BaseModel):
    """Relevance and keyword-oriented feedback."""

    relevance_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Cosine similarity of TF-IDF vectors (0–1, higher = closer match).",
    )
    matching_keywords: list[str] = Field(
        default_factory=list,
        description="Terms and phrases with weight in both resume and job text.",
    )
    missing_keywords: list[str] = Field(
        default_factory=list,
        description="Strong job-post terms with low presence in the resume.",
    )
    suggestions: list[str] = Field(
        default_factory=list,
        description="Actionable nudges to improve alignment (illustrative, not career advice).",
    )
