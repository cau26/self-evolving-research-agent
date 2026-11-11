"""Planner agent.

Defines :class:`PlannerAgent`, responsible for turning a raw user research
request into a structured :class:`~core.schemas.ResearchPlan` (objective,
ordered steps, and constraints) that the rest of the pipeline builds on.

Phase 1 note: :meth:`run` raises ``NotImplementedError``.
"""

from __future__ import annotations

from agents.base_agent import BaseAgent
from core.schemas import ResearchPlan


class PlannerAgent(BaseAgent):
    """Creates structured research plans from user input."""

    name = "planner"

    def run(self, user_input: str) -> ResearchPlan:
        """Produce a research plan for the given request.

        Args:
            user_input: The natural-language research request.

        Returns:
            A structured :class:`~core.schemas.ResearchPlan`.

        Raises:
            NotImplementedError: Planning logic is defined in a later phase.
        """
        raise NotImplementedError("PlannerAgent.run is not implemented yet.")
