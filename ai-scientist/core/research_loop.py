"""Research loop orchestrator.

Defines :class:`ResearchLoop`, the top-level coordinator that wires the agents
together and drives the end-to-end workflow:

    User Input -> Planner -> Idea Generator -> Experiment Agent
               -> Reviewer -> Iteration Manager -> (repeat or stop)

The loop owns the agent instances and the iteration manager, but delegates all
real work to them. It is implemented with native Python control flow (no
LangGraph / CrewAI) so the orchestration stays explicit and easy to extend
toward tree search and research memory later.

Phase 1 note: ``run`` and the per-stage helpers raise ``NotImplementedError``.
"""

from __future__ import annotations

from agents.experiment_agent import ExperimentAgent
from agents.idea_generator import IdeaGeneratorAgent
from agents.planner import PlannerAgent
from agents.reviewer import ReviewerAgent
from core.iteration_manager import IterationManager
from core.state import ResearchState


class ResearchLoop:
    """Coordinates the agents and the iteration manager into one workflow."""

    def __init__(
        self,
        planner: PlannerAgent | None = None,
        idea_generator: IdeaGeneratorAgent | None = None,
        experiment_agent: ExperimentAgent | None = None,
        reviewer: ReviewerAgent | None = None,
        iteration_manager: IterationManager | None = None,
    ) -> None:
        """Assemble the loop from its collaborators.

        All collaborators are injectable to keep the loop testable; defaults are
        the standard agent implementations.
        """
        self.planner = planner or PlannerAgent()
        self.idea_generator = idea_generator or IdeaGeneratorAgent()
        self.experiment_agent = experiment_agent or ExperimentAgent()
        self.reviewer = reviewer or ReviewerAgent()
        self.iteration_manager = iteration_manager or IterationManager()

    def run(self, user_input: str) -> ResearchState:
        """Run the full research loop for the given request.

        Args:
            user_input: The natural-language research request.

        Returns:
            The final :class:`ResearchState` once the loop stops.

        Raises:
            NotImplementedError: The loop body is defined in a later phase.
        """
        raise NotImplementedError("ResearchLoop.run is not implemented yet.")

    def step(self, state: ResearchState) -> ResearchState:
        """Execute a single Planner -> ... -> Reviewer pass over the state.

        Raises:
            NotImplementedError: Single-step logic is defined in a later phase.
        """
        raise NotImplementedError("ResearchLoop.step is not implemented yet.")
