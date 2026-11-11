"""Experiment agent.

Defines :class:`ExperimentAgent`, responsible for executing the experiment for
a given research idea and returning a structured
:class:`~core.schemas.ExperimentResult` (metrics, artifacts, logs). It delegates
the actual run to the experiment runner in :mod:`tools.experiment_runner`.

Phase 1 note: :meth:`run` raises ``NotImplementedError`` - no ML experiments
are executed.
"""

from __future__ import annotations

from agents.base_agent import BaseAgent
from core.schemas import ExperimentResult, ResearchIdea


class ExperimentAgent(BaseAgent):
    """Executes research experiments for a given idea."""

    name = "experiment"

    def run(self, idea: ResearchIdea) -> ExperimentResult:
        """Execute the experiment for a research idea.

        Args:
            idea: The hypothesis / idea to test.

        Returns:
            A structured :class:`~core.schemas.ExperimentResult`.

        Raises:
            NotImplementedError: Experiment execution is defined in a later phase.
        """
        raise NotImplementedError("ExperimentAgent.run is not implemented yet.")
