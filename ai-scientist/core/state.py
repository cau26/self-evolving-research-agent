"""Mutable research state.

Defines :class:`ResearchState`, the single object that carries data through one
run of the research loop. Agents read from and write to this state rather than
passing many loose arguments around, which keeps the orchestration code simple
and makes the full run inspectable at any point.

Phase 1 note: the state is a plain container with placeholder mutation helpers.
No orchestration logic lives here.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from core.schemas import (
    ExperimentResult,
    IterationRecord,
    ResearchIdea,
    ResearchPlan,
    Review,
)


class ResearchState(BaseModel):
    """Carries the evolving state of a single research run."""

    user_input: str = Field(default="", description="Original research request.")
    iteration: int = Field(default=0, ge=0, description="Current iteration index.")

    # Latest artifacts for the current iteration.
    plan: ResearchPlan | None = None
    ideas: list[ResearchIdea] = Field(default_factory=list)
    results: list[ExperimentResult] = Field(default_factory=list)
    reviews: list[Review] = Field(default_factory=list)

    # Accumulated history across iterations.
    history: list[IterationRecord] = Field(default_factory=list)

    def snapshot(self) -> IterationRecord:
        """Capture the current iteration as an :class:`IterationRecord`.

        Raises:
            NotImplementedError: History snapshotting is defined in a later phase.
        """
        raise NotImplementedError("ResearchState.snapshot is not implemented yet.")

    def reset_iteration(self) -> None:
        """Clear per-iteration artifacts before starting a new iteration.

        Raises:
            NotImplementedError: Reset logic is defined in a later phase.
        """
        raise NotImplementedError("ResearchState.reset_iteration is not implemented yet.")
