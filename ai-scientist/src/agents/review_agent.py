"""Evaluate experiment results and suggest the next research direction."""

from __future__ import annotations

import json
from typing import Optional, Protocol, TypeVar

from pydantic import BaseModel

from src.core.schema import ExperimentResult, ResearchIdea, ResearchPlan, Review

T = TypeVar("T", bound=BaseModel)

REVIEW_SYSTEM_PROMPT = """You are the Review Agent for an automated scientific research loop.
Evaluate the supplied ExperimentResult (and optional ResearchIdea / ResearchPlan) and return a
structured Review object.

Rules:
- Base your evaluation strictly on the provided metrics, logs, execution status, and traceback.
  Never invent metrics or claim an experiment succeeded if success=False.
- Score overall quality in [0, 10], score_soundness in [1, 5], and score_novelty in [1, 5].
- If success=False, assign a low overall score (<= 4.0), set accepted=False and
  hypothesis_confirmed=False, diagnose the error from logs/traceback, and provide concrete
  repair or next-step suggestions in suggested_next_steps.
- Keep feedback and suggested_next_steps concise, actionable, and grounded in evidence.
"""


class StructuredLLM(Protocol):
    """Minimal protocol for structured LLM output, enabling offline mocking."""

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
        """Generate a validated Pydantic instance for ``schema_cls``."""


class ReviewAgent:
    """Critique experiment evidence and produce a structured Review."""

    def __init__(
        self,
        llm: Optional[StructuredLLM] = None,
        *,
        model: Optional[str] = None,
    ) -> None:
        if llm is None:
            from src.llm.client import LLMClient

            llm = LLMClient()
        self.llm = llm
        self.model = model

    def run(
        self,
        result: ExperimentResult,
        idea: Optional[ResearchIdea] = None,
        plan: Optional[ResearchPlan] = None,
    ) -> Review:
        """Review ``result`` and return a validated Review bound to ``result.idea_id``."""
        if not isinstance(result, ExperimentResult):
            raise TypeError("ReviewAgent requires an ExperimentResult.")

        payload: dict[str, object] = {
            "experiment_result": {
                "idea_id": result.idea_id,
                "success": result.success,
                "metrics": result.metrics,
                "logs": result.logs[-4000:] if result.logs else "",
                "execution_time_seconds": result.execution_time_seconds,
                "error_traceback": result.error_traceback,
            }
        }
        if idea is not None:
            payload["idea"] = {
                "id": idea.id,
                "title": idea.title,
                "hypothesis": idea.hypothesis,
                "observable_prediction": idea.observable_prediction,
            }
        if plan is not None:
            payload["plan"] = {
                "objective": plan.objective,
                "benchmark_name": plan.benchmark_name,
                "baseline_metrics": plan.baseline_metrics,
            }

        prompt = (
            "Evaluate the following experiment result and produce a structured Review:\n\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )
        raw = self.llm.structured(
            Review,
            prompt,
            model=self.model,
            agent_name="review_agent",
            system_prompt=REVIEW_SYSTEM_PROMPT,
            temperature=0.2,
        )
        review = Review.model_validate(raw)

        # Enforce provenance and failure invariants regardless of LLM output.
        updates: dict[str, object] = {
            "idea_id": result.idea_id,
            "score": max(0.0, min(10.0, float(review.score))),
        }
        if not result.success:
            updates["accepted"] = False
            updates["hypothesis_confirmed"] = False
            updates["score"] = min(float(updates["score"]), 4.0)
            if not review.suggested_next_steps.strip():
                updates["suggested_next_steps"] = (
                    "Inspect error_traceback and fix runtime/code issues before re-running."
                )

        return review.model_copy(update=updates)
