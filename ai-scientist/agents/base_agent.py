"""Base agent.

Defines :class:`BaseAgent`, the common contract every research agent shares.
It centralizes the pieces each agent needs - a name, an optional LLM client,
and an optional prompt template - so concrete agents only implement their own
:meth:`run` behavior.

Phase 1 note: :meth:`run` is abstract (raises ``NotImplementedError``) and no
LLM calls are made.
"""

from __future__ import annotations

from typing import Any

from tools.llm_client import LLMClient


class BaseAgent:
    """Abstract base class for all research agents."""

    #: Human-readable agent name; subclasses should override.
    name: str = "base"

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        prompt_template: str | None = None,
    ) -> None:
        """Store shared collaborators.

        Args:
            llm_client: Client used for model calls (unused in Phase 1).
            prompt_template: Optional prompt text loaded from ``prompts/``.
        """
        self.llm_client = llm_client or LLMClient()
        self.prompt_template = prompt_template

    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the agent's single responsibility.

        Subclasses must override this with a typed signature.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError("Subclasses must implement run().")
