"""FastAPI — resume vs. job description keyword match (OpenAPI at /docs)."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from resume_matcher import __version__
from resume_matcher.config import get_settings
from resume_matcher.schemas import MatchRequest, MatchResponse
from resume_matcher.service import match_resume_to_job


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Resume Keyword Matcher API",
        description=(
            "Compares a **resume** with a **job description** using **TF–IDF** "
            "vectors and **cosine similarity**. Returns a relevance score (0–1), "
            "overlapping terms, likely gaps, and short improvement nudges. "
            "This is a lexical tool — not a substitute for a human recruiter or embedding model."
        ),
        version=__version__,
        contact={
            "name": "Deepak Radhakrishnan",
            "url": "https://www.deepakradhakrishnan.com",
        },
        license_info={"name": "MIT"},
        openapi_tags=[{"name": "match", "description": "Resume ↔ job text comparison"}],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origin_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["health"], summary="Liveness / readiness")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/", tags=["meta"], include_in_schema=False)
    def root() -> dict[str, Any]:
        return {
            "service": "resume-keyword-matcher",
            "version": __version__,
            "docs": "/docs",
            "redoc": "/redoc",
            "health": "/health",
        }

    @app.post(
        "/api/v1/match",
        response_model=MatchResponse,
        tags=["match"],
        summary="Relevance score + keyword overlap and gaps",
    )
    def match(body: MatchRequest) -> MatchResponse:
        try:
            score, m_kw, miss_kw, sugg = match_resume_to_job(
                body.resume, body.job_description
            )
            return MatchResponse(
                relevance_score=score,
                matching_keywords=m_kw,
                missing_keywords=miss_kw,
                suggestions=sugg,
            )
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(e)) from e

    return app


app = create_app()
