"""Evaluate experiment results and suggest the next research direction."""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional, Protocol, TypeVar

from pydantic import BaseModel

from src.core.schema import ExperimentResult, ResearchIdea, ResearchPlan, Review

T = TypeVar("T", bound=BaseModel)

_MAX_DIFF_CHARS = 8000
_PREFERRED_PRIMARY_METRICS = (
    "test_accuracy",
    "kl_divergence",
    "accuracy",
    "val_accuracy",
    "f1",
    "test_loss",
    "val_loss",
    "loss",
)
_MINIMIZE_KEYWORDS = ("loss", "kl", "error", "mse", "mae", "rmse")

REVIEW_SYSTEM_PROMPT = """You are the Review Agent for an automated scientific research loop.
Evaluate the supplied ExperimentResult (including diff_patch), baseline_comparison (B0 and delta),
and optional ResearchIdea / ResearchPlan, and return a structured Review object.

Rules:
- Base your evaluation strictly on the provided metrics, diff_patch, baseline_comparison, logs,
  execution status, and traceback. Never invent metrics or claim an experiment succeeded if
  success=False.
- Inspect diff_patch to verify that the code change actually implements the proposed hypothesis
  and does not alter the evaluation split, seed protocol, or introduce data leakage.
- Use baseline_comparison (baseline_metrics B0 and signed delta, where delta > 0 means improvement
  over baseline) as the primary quantitative criterion.
- Score overall quality in [0, 10], score_soundness in [1, 5], and score_novelty in [1, 5].
- If success=False, assign a low overall score (<= 4.0), set accepted=False and
  hypothesis_confirmed=False, diagnose the error from logs/traceback, and provide concrete
  repair or next-step suggestions in suggested_next_steps.
- If delta is provided and delta <= 0 (no improvement or performance degradation vs baseline B0),
  you MUST set hypothesis_confirmed=False, accepted=False, and overall score <= 5.0, explain why
  the change failed to beat baseline, and recommend a concrete alternative direction.
- Keep feedback and suggested_next_steps concise, actionable, and grounded in evidence.
"""


def _normalize_baseline_metrics(raw: Mapping[str, Any]) -> dict[str, float]:
    """Validate and coerce baseline metrics into ``dict[str, float]``."""
    metrics: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("baseline_metrics keys must be non-empty strings.")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"baseline_metrics[{key!r}] must be a real number.")
        metrics[key] = float(value)
    return metrics


def _resolve_baseline_comparison(
    result: ExperimentResult,
    *,
    baseline_metrics: dict[str, float],
    primary_metric: Optional[str],
    primary_goal: Optional[str],
    explicit_delta: Optional[float],
) -> dict[str, Any]:
    """Build baseline comparison summary and signed delta (> 0 means better than B0)."""
    resolved_metric = primary_metric
    if resolved_metric is None and baseline_metrics:
        common = [key for key in baseline_metrics if key in result.metrics]
        if len(common) == 1:
            resolved_metric = common[0]
        elif len(common) > 1:
            for candidate in _PREFERRED_PRIMARY_METRICS:
                if candidate in common:
                    resolved_metric = candidate
                    break

    resolved_goal = primary_goal if primary_goal in {"maximize", "minimize"} else None
    if resolved_goal is None and resolved_metric is not None:
        lower_name = resolved_metric.lower()
        resolved_goal = (
            "minimize"
            if any(token in lower_name for token in _MINIMIZE_KEYWORDS)
            else "maximize"
        )

    baseline_value: Optional[float] = (
        float(baseline_metrics[resolved_metric])
        if resolved_metric is not None and resolved_metric in baseline_metrics
        else None
    )
    experiment_value: Optional[float] = (
        float(result.metrics[resolved_metric])
        if resolved_metric is not None and resolved_metric in result.metrics
        else None
    )

    computed_delta = explicit_delta
    if (
        computed_delta is None
        and result.success
        and baseline_value is not None
        and experiment_value is not None
    ):
        computed_delta = (
            baseline_value - experiment_value
            if resolved_goal == "minimize"
            else experiment_value - baseline_value
        )

    return {
        "baseline_metrics": baseline_metrics,
        "primary_metric": resolved_metric,
        "primary_goal": resolved_goal,
        "baseline_primary_value": baseline_value,
        "experiment_primary_value": experiment_value,
        "delta": computed_delta,
        "improved_over_baseline": (
            computed_delta > 0.0 if computed_delta is not None else None
        ),
    }


def _truncate_diff(diff_patch: str) -> str:
    """Keep diff_patch bounded for LLM context without dropping empty strings."""
    if len(diff_patch) <= _MAX_DIFF_CHARS:
        return diff_patch
    return diff_patch[:_MAX_DIFF_CHARS] + "\n... [diff truncated]"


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
        *,
        baseline_metrics: Optional[Mapping[str, float]] = None,
        primary_metric: Optional[str] = None,
        primary_goal: Optional[str] = None,
        delta: Optional[float] = None,
        enforce_delta_guard: bool = True,
    ) -> Review:
        """Review ``result`` and return a validated Review bound to ``result.idea_id``."""
        if not isinstance(result, ExperimentResult):
            raise TypeError("ReviewAgent requires an ExperimentResult.")
        if baseline_metrics is not None and not isinstance(baseline_metrics, Mapping):
            raise TypeError("baseline_metrics must be a mapping of metric names to numbers.")
        if delta is not None and (
            isinstance(delta, bool) or not isinstance(delta, (int, float))
        ):
            raise TypeError("delta must be a real number or None.")

        effective_baseline = (
            _normalize_baseline_metrics(baseline_metrics)
            if baseline_metrics is not None
            else (dict(plan.baseline_metrics) if plan is not None else {})
        )
        effective_primary_metric = (
            primary_metric
            if primary_metric is not None
            else (plan.primary_metric if plan is not None else None)
        )
        effective_primary_goal = (
            primary_goal
            if primary_goal is not None
            else (plan.primary_goal if plan is not None else None)
        )
        explicit_delta = float(delta) if delta is not None else None

        baseline_comparison = _resolve_baseline_comparison(
            result,
            baseline_metrics=effective_baseline,
            primary_metric=effective_primary_metric,
            primary_goal=effective_primary_goal,
            explicit_delta=explicit_delta,
        )
        computed_delta: Optional[float] = baseline_comparison["delta"]

        payload: dict[str, object] = {
            "experiment_result": {
                "idea_id": result.idea_id,
                "success": result.success,
                "metrics": result.metrics,
                "diff_patch": _truncate_diff(result.diff_patch or ""),
                "logs": result.logs[-4000:] if result.logs else "",
                "execution_time_seconds": result.execution_time_seconds,
                "error_traceback": result.error_traceback,
            }
        }
        if effective_baseline or computed_delta is not None:
            payload["baseline_comparison"] = baseline_comparison
        if idea is not None:
            payload["idea"] = {
                "id": idea.id,
                "title": idea.title,
                "hypothesis": idea.hypothesis,
                "observable_prediction": idea.observable_prediction,
                "code_changes_plan": idea.code_changes_plan,
            }
        if plan is not None:
            payload["plan"] = {
                "objective": plan.objective,
                "benchmark_name": plan.benchmark_name,
                "baseline_metrics": effective_baseline,
                "primary_metric": baseline_comparison["primary_metric"],
                "primary_goal": baseline_comparison["primary_goal"],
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

        # Enforce provenance, score bounds, failure, and non-positive delta invariants.
        updates: dict[str, object] = {
            "idea_id": result.idea_id,
            "score": max(0.0, min(10.0, float(review.score))),
        }
        if review.score_soundness != 0.0:
            updates["score_soundness"] = max(1.0, min(5.0, float(review.score_soundness)))
        if review.score_novelty != 0.0:
            updates["score_novelty"] = max(1.0, min(5.0, float(review.score_novelty)))
        if not result.success:
            updates["accepted"] = False
            updates["hypothesis_confirmed"] = False
            updates["score"] = min(float(updates["score"]), 4.0)
            if not review.suggested_next_steps.strip():
                updates["suggested_next_steps"] = (
                    "Inspect error_traceback and fix runtime/code issues before re-running."
                )
        elif enforce_delta_guard and computed_delta is not None and computed_delta <= 0.0:
            updates["hypothesis_confirmed"] = False
            updates["accepted"] = False
            updates["score"] = min(float(updates["score"]), 5.0)
            if not review.suggested_next_steps.strip():
                updates["suggested_next_steps"] = (
                    f"Experiment did not improve over baseline (delta={computed_delta:+.4f}). "
                    "Analyze diff_patch and try a different hypothesis."
                )

        return review.model_copy(update=updates)
