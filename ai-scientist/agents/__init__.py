"""Agents package.

Contains the four research agents and their shared base class. Each agent has a
single, well-defined responsibility and communicates only through the schemas
defined in :mod:`core.schemas`:

- :class:`~agents.planner.PlannerAgent` - builds the research plan.
- :class:`~agents.idea_generator.IdeaGeneratorAgent` - generates hypotheses.
- :class:`~agents.experiment_agent.ExperimentAgent` - runs experiments.
- :class:`~agents.reviewer.ReviewerAgent` - evaluates results.
"""

from agents.base_agent import BaseAgent
from agents.experiment_agent import ExperimentAgent
from agents.idea_generator import IdeaGeneratorAgent
from agents.planner import PlannerAgent
from agents.reviewer import ReviewerAgent

__all__ = [
    "BaseAgent",
    "ExperimentAgent",
    "IdeaGeneratorAgent",
    "PlannerAgent",
    "ReviewerAgent",
]
