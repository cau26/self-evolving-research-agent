"""LLM client wrapper.

Defines :class:`LLMClient`, the single abstraction all agents use to talk to a
language model. Isolating provider details here means agents never import a
vendor SDK directly, and swapping providers (or mocking the client in tests) is
a one-place change.

Phase 1 note: no network calls are made. :meth:`complete` raises
``NotImplementedError``.
"""

from __future__ import annotations

from config import settings


class LLMClient:
    """Provider-agnostic interface for language model completions."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        """Capture connection parameters from args or shared settings.

        Args:
            provider: Provider name (defaults to ``settings.llm_provider``).
            model: Model id (defaults to ``settings.llm_model``).
            api_key: API key (defaults to ``settings.llm_api_key``).
            base_url: Optional custom base URL.
        """
        self.provider = provider or settings.llm_provider
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.base_url = base_url or settings.llm_base_url

    def complete(self, prompt: str, **kwargs: object) -> str:
        """Return a model completion for ``prompt``.

        Raises:
            NotImplementedError: Real LLM integration lands in a later phase.
        """
        raise NotImplementedError("LLMClient.complete is not implemented yet.")
