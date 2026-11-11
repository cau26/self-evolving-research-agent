"""Skeleton tests for :mod:`core.iteration_manager`.

Phase 1 checks construction and default configuration, and that decision
methods raise ``NotImplementedError`` until implemented.
"""

from __future__ import annotations

import pytest

from core.iteration_manager import IterationManager
from core.state import ResearchState


def test_iteration_manager_uses_default_max_iterations() -> None:
    manager = IterationManager()
    assert manager.max_iterations >= 1
    assert manager.history == []


def test_iteration_manager_respects_explicit_max() -> None:
    manager = IterationManager(max_iterations=3)
    assert manager.max_iterations == 3


def test_should_continue_not_implemented() -> None:
    manager = IterationManager()
    with pytest.raises(NotImplementedError):
        manager.should_continue(ResearchState())
