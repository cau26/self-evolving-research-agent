"""Core package.

Holds the framework-agnostic building blocks of the autonomous research
system: the data schemas, the mutable research state, and the iteration
manager.

This package has no dependency on any specific agent implementation; agents
depend on core, not the other way around. For that reason the top-level
orchestrator :class:`~core.research_loop.ResearchLoop` is intentionally NOT
re-exported here - it sits above the agent layer and must be imported directly
(``from core.research_loop import ResearchLoop``) to avoid a circular import.
"""

from core.iteration_manager import IterationManager
from core.state import ResearchState

__all__ = ["IterationManager", "ResearchState"]
