"""Reviewer agent.

Defines :class:`ReviewerAgent`, responsible for evaluating an
:class:`~core.schemas.ExperimentResult` and producing a
:class:`~core.schemas.Review` with a score, strengths, weaknesses, and
suggestions. Its output feeds the Iteration Manager's stop/continue decision.

Phase 1 note: :meth:`run` raises ``NotImplementedError``.
"""

from __future__ import annotations

from agents.base_agent import BaseAgent
from core.schemas import ExperimentResult, Review


class ReviewerAgent(BaseAgent):
    """Evaluates experimental results and provides feedback."""

    name = "reviewer"

    def run(self, result: ExperimentResult) -> Review:
        """Review an experiment result.

        Args:
            result: The experiment outcome to evaluate.

        Returns:
            A structured :class:`~core.schemas.Review`.

        Raises:
            NotImplementedError: Review logic is defined in a later phase.
        """
        raise NotImplementedError("ReviewerAgent.run is not implemented yet.")
