"""Shared data schemas for the research pipeline.

Defines the Pydantic models that agents exchange as they pass work down the
pipeline: the research plan, generated ideas, experiment results, and reviews.
These schemas are the stable contract between components, so changing them is
an intentional, cross-cutting decision.

Phase 1 note: fields are deliberately lightweight placeholders. Expand them as
the real agent logic is designed, but keep each model focused on one stage of
the workflow.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Status(str, Enum):
    """Lifecycle status shared by pipeline artifacts."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class ResearchPlan(BaseModel):
    """Structured research plan produced by the Planner Agent."""

    objective: str = Field(..., description="High-level research objective.")
    steps: list[str] = Field(default_factory=list, description="Ordered plan steps.")
    constraints: list[str] = Field(default_factory=list, description="Known constraints.")
    created_at: datetime = Field(default_factory=_utcnow)


class ResearchIdea(BaseModel):
    """A single hypothesis / experimental idea from the Idea Generator."""

    title: str = Field(..., description="Short name for the idea.")
    hypothesis: str = Field(..., description="The hypothesis to test.")
    rationale: str = Field(default="", description="Why this idea is worth testing.")
    expected_outcome: str = Field(default="", description="Predicted result.")


class ExperimentResult(BaseModel):
    """Outcome of running an experiment via the Experiment Agent."""

    idea_title: str = Field(..., description="Idea this result belongs to.")
    status: Status = Field(default=Status.PENDING)
    metrics: dict[str, float] = Field(default_factory=dict, description="Numeric metrics.")
    artifacts: list[str] = Field(default_factory=list, description="Paths to artifacts.")
    logs: str = Field(default="", description="Captured run logs.")
    created_at: datetime = Field(default_factory=_utcnow)


class Review(BaseModel):
    """Evaluation of an experiment result by the Reviewer Agent."""

    idea_title: str = Field(..., description="Idea this review belongs to.")
    score: float = Field(default=0.0, ge=0.0, le=1.0, description="Quality score [0, 1].")
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    accept: bool = Field(default=False, description="Whether the result is accepted.")


class IterationRecord(BaseModel):
    """Full snapshot of one research iteration, persisted as history."""

    index: int = Field(..., ge=0, description="Zero-based iteration index.")
    plan: ResearchPlan | None = None
    ideas: list[ResearchIdea] = Field(default_factory=list)
    results: list[ExperimentResult] = Field(default_factory=list)
    reviews: list[Review] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)
