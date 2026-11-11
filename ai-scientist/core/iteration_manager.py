"""Iteration manager.

Defines :class:`IterationManager`, which owns the cross-iteration concerns of
the research loop: recording each iteration into history, persisting it through
the storage layer, and deciding whether the loop should continue or stop.

The manager is deliberately separate from :class:`~core.research_loop.ResearchLoop`
so that stopping policy and history management can evolve (e.g. toward agentic
tree search and research memory) without touching the orchestration flow.

Phase 1 note: all decision logic raises ``NotImplementedError``.
"""

from __future__ import annotations

from config import settings
from core.schemas import IterationRecord
from core.state import ResearchState


class IterationManager:
    """Manages research iterations, history, and stopping conditions."""

    def __init__(self, max_iterations: int | None = None) -> None:
        """Initialize the manager.

        Args:
            max_iterations: Hard cap on iterations. Falls back to the configured
                ``settings.max_iterations`` when not provided.
        """
        self.max_iterations: int = max_iterations or settings.max_iterations
        self.history: list[IterationRecord] = []

    def record(self, state: ResearchState) -> IterationRecord:
        """Append the current state as an iteration record to history.

        Raises:
            NotImplementedError: Recording logic is defined in a later phase.
        """
        raise NotImplementedError("IterationManager.record is not implemented yet.")

    def should_continue(self, state: ResearchState) -> bool:
        """Decide whether another iteration should run.

        Raises:
            NotImplementedError: Stopping-condition logic is defined in a later phase.
        """
        raise NotImplementedError("IterationManager.should_continue is not implemented yet.")

    def advance(self, state: ResearchState) -> ResearchState:
        """Prepare state for the next iteration.

        Raises:
            NotImplementedError: Advancement logic is defined in a later phase.
        """
        raise NotImplementedError("IterationManager.advance is not implemented yet.")
