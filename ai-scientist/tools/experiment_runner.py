"""Experiment runner.

Defines :class:`ExperimentRunner`, the low-level utility that actually executes
an experiment (e.g. a baseline script) and collects its raw outputs. The
:class:`~agents.experiment_agent.ExperimentAgent` uses this so that execution
mechanics stay separate from agent-level decision making.

Phase 1 note: :meth:`run` raises ``NotImplementedError`` - no experiments are
executed.
"""

from __future__ import annotations

from core.schemas import ExperimentResult, ResearchIdea


class ExperimentRunner:
    """Executes a single experiment and captures its outputs."""

    def run(self, idea: ResearchIdea) -> ExperimentResult:
        """Run the experiment described by ``idea``.

        Args:
            idea: The idea / hypothesis to evaluate.

        Returns:
            A structured :class:`~core.schemas.ExperimentResult`.

        Raises:
            NotImplementedError: Execution logic is defined in a later phase.
        """
        raise NotImplementedError("ExperimentRunner.run is not implemented yet.")
