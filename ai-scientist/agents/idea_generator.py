"""Idea generator agent.

Defines :class:`IdeaGeneratorAgent`, responsible for expanding a research plan
into a set of concrete, testable hypotheses - each a
:class:`~core.schemas.ResearchIdea` with a hypothesis, rationale, and expected
outcome.

Phase 1 note: :meth:`run` raises ``NotImplementedError``.
"""

from __future__ import annotations

from agents.base_agent import BaseAgent
from core.schemas import ResearchIdea, ResearchPlan


class IdeaGeneratorAgent(BaseAgent):
    """Generates research hypotheses and experimental ideas."""

    name = "idea_generator"

    def run(self, plan: ResearchPlan) -> list[ResearchIdea]:
        """Generate candidate research ideas for a plan.

        Args:
            plan: The structured plan produced by the Planner Agent.

        Returns:
            A list of :class:`~core.schemas.ResearchIdea` candidates.

        Raises:
            NotImplementedError: Idea-generation logic is defined in a later phase.
        """
        raise NotImplementedError("IdeaGeneratorAgent.run is not implemented yet.")
