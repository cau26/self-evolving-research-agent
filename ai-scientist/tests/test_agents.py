"""Skeleton tests for the agents package.

Phase 1 confirms each agent constructs and that its ``run`` method raises
``NotImplementedError`` until the real logic is added.
"""

from __future__ import annotations

import pytest

from agents import (
    ExperimentAgent,
    IdeaGeneratorAgent,
    PlannerAgent,
    ReviewerAgent,
)
from core.schemas import ExperimentResult, ResearchIdea, ResearchPlan


def test_planner_run_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        PlannerAgent().run("example request")


def test_idea_generator_run_not_implemented() -> None:
    plan = ResearchPlan(objective="demo")
    with pytest.raises(NotImplementedError):
        IdeaGeneratorAgent().run(plan)


def test_experiment_agent_run_not_implemented() -> None:
    idea = ResearchIdea(title="demo", hypothesis="h")
    with pytest.raises(NotImplementedError):
        ExperimentAgent().run(idea)


def test_reviewer_run_not_implemented() -> None:
    result = ExperimentResult(idea_title="demo")
    with pytest.raises(NotImplementedError):
        ReviewerAgent().run(result)
