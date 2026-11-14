"""Provider-independent interface for future language model integration."""


class LLMClient:
    def complete(self, prompt: str, *, model: str) -> str:
        raise NotImplementedError("LLM integration is not implemented yet.")
