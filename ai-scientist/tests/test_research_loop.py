"""Skeleton tests for :mod:`core.research_loop`.

Phase 1 verifies only that the loop wires up and that unimplemented behavior
correctly raises ``NotImplementedError``. Behavioral tests arrive with the real
implementation in later phases.
"""

from __future__ import annotations

import pytest

from core.research_loop import ResearchLoop


def test_research_loop_constructs_with_defaults() -> None:
    loop = ResearchLoop()
    assert loop.planner is not None
    assert loop.idea_generator is not None
    assert loop.experiment_agent is not None
    assert loop.reviewer is not None
    assert loop.iteration_manager is not None


def test_run_is_not_implemented() -> None:
    loop = ResearchLoop()
    with pytest.raises(NotImplementedError):
        loop.run("example research request")
