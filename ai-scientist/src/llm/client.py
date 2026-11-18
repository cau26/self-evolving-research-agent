"""Unified multi-provider LLM client built on LangChain."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, TypeVar

import yaml
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_DEFAULT_MODEL = "gemini-3.8-flash"
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"


class LLMClient:
    """Provider-independent LangChain wrapper for all research agents."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        """Load environment variables and optional model configuration."""
        load_dotenv()
        self.call_count: int = 0
        self.config: dict[str, Any] = self._load_config(config_path)

    @staticmethod
    def _load_config(config_path: Optional[Path]) -> dict[str, Any]:
        """Read YAML model configuration if present."""
        if config_path is not None:
            path = Path(config_path)
            if not path.exists():
                raise FileNotFoundError(f"Model config file not found: {path}")
        elif _DEFAULT_CONFIG_PATH.exists():
            path = _DEFAULT_CONFIG_PATH
        else:
            return {}

        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return data if isinstance(data, dict) else {}

    def _resolve_agent_config(self, agent_name: Optional[str]) -> dict[str, Any]:
        """Merge default config with agent-specific overrides from models.yaml."""
        default_cfg = self.config.get("default")
        merged: dict[str, Any] = dict(default_cfg) if isinstance(default_cfg, dict) else {}

        if not agent_name:
            return merged

        agents_cfg = self.config.get("agents")
        if not isinstance(agents_cfg, dict):
            return merged

        agent_entry = agents_cfg.get(agent_name)
        if isinstance(agent_entry, str) and agent_entry.strip():
            merged["model"] = agent_entry.strip()
        elif isinstance(agent_entry, dict):
            for key, value in agent_entry.items():
                if value is not None:
                    merged[key] = value
        return merged

    @staticmethod
    def _first_env(*names: Optional[str]) -> Optional[str]:
        """Return the first non-empty environment variable among the given names."""
        for name in names:
            if not name:
                continue
            value = os.getenv(name)
            if value and value.strip():
                return value.strip()
        return None

    @staticmethod
    def _build_messages(prompt: str, system_prompt: Optional[str]) -> list[BaseMessage]:
        """Construct LangChain message list from optional system and user prompts."""
        messages: list[BaseMessage] = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        return messages

    @staticmethod
    def _extract_text(content: Any) -> str:
        """Normalize LangChain AIMessage content into a plain string."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
            return "".join(parts)
        return str(content)

    def get_model(
        self,
        agent_name: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.7,
    ) -> BaseChatModel:
        """Return a configured LangChain ChatModel for Gemini or OpenAI-compatible APIs."""
        cfg = self._resolve_agent_config(agent_name)
        resolved_model = (
            model_name
            or cfg.get("model")
            or self._first_env("LLM_MODEL")
            or _DEFAULT_MODEL
        )
        provider_hint = str(cfg.get("provider") or "").lower()
        is_gemini = "gemini" in resolved_model.lower() or provider_hint in {"google", "gemini"}

        if is_gemini:
            api_key = self._first_env(
                cfg.get("api_key_env"),
                "GOOGLE_API_KEY",
                "GEMINI_API_KEY",
            )
            if not api_key:
                raise ValueError(
                    f"Missing API key for Gemini model '{resolved_model}'. "
                    "Please set GOOGLE_API_KEY or GEMINI_API_KEY in your .env file."
                )
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
            except ImportError as exc:
                raise ImportError(
                    "langchain-google-genai is required for Gemini models. "
                    "Install it with: pip install langchain-google-genai"
                ) from exc

            return ChatGoogleGenerativeAI(
                model=resolved_model,
                google_api_key=api_key,
                temperature=temperature,
            )

        api_key = self._first_env(
            cfg.get("api_key_env"),
            "OPENAI_API_KEY",
            "DEEPSEEK_API_KEY",
            "LLM_API_KEY",
        )
        if not api_key:
            raise ValueError(
                f"Missing API key for OpenAI-compatible model '{resolved_model}'. "
                "Please set OPENAI_API_KEY, DEEPSEEK_API_KEY, or LLM_API_KEY in your .env file."
            )

        base_url = self._first_env(
            cfg.get("base_url_env"),
            "OPENAI_BASE_URL",
            "LLM_BASE_URL",
        )

        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ImportError(
                "langchain-openai is required for OpenAI-compatible models. "
                "Install it with: pip install langchain-openai"
            ) from exc

        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "api_key": api_key,
            "temperature": temperature,
        }
        if base_url:
            kwargs["base_url"] = base_url

        return ChatOpenAI(**kwargs)

    def complete(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        agent_name: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
    ) -> str:
        """Generate a plain-text completion from the configured LLM."""
        chat_model = self.get_model(
            agent_name=agent_name,
            model_name=model,
            temperature=temperature,
        )
        messages = self._build_messages(prompt, system_prompt)
        self.call_count += 1
        response = chat_model.invoke(messages)
        return self._extract_text(response.content)

    def structured(
        self,
        schema_cls: type[T],
        prompt: str,
        *,
        model: Optional[str] = None,
        agent_name: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
    ) -> T:
        """Generate a validated Pydantic v2 instance using structured output."""
        chat_model = self.get_model(
            agent_name=agent_name,
            model_name=model,
            temperature=temperature,
        )
        structured_llm = chat_model.with_structured_output(schema_cls)
        messages = self._build_messages(prompt, system_prompt)
        self.call_count += 1
        result = structured_llm.invoke(messages)
        if isinstance(result, schema_cls):
            return result
        return schema_cls.model_validate(result)
