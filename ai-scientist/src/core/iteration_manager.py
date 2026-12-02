"""Coordinate research iterations, baseline loading, budget sync, and persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

from src.core.budget import Budget
from src.core.schema import (
    CumulativeMemory,
    ExperimentResult,
    HumanFeedback,
    IterationRecord,
    LoopMode,
    NoveltyAssessment,
    ResearchIdea,
    ResearchPlan,
    Review,
)
from src.core.selection_strategy import SelectionStrategy
from src.core.store import Store

ApprovalCallback = Callable[[str, dict[str, Any]], HumanFeedback]


def load_baseline_snapshot(source_path: Path) -> dict[str, Any]:
    """Load baseline metrics and metadata from ``<benchmark>/baseline_out/metrics.json``."""
    metrics_path = Path(source_path).parent / "baseline_out" / "metrics.json"
    if not metrics_path.is_file():
        return {}
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}

    raw_metrics = payload.get("metrics")
    baseline_metrics: dict[str, float] = {}
    if isinstance(raw_metrics, dict):
        for key, value in raw_metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                baseline_metrics[str(key)] = float(value)

    primary_metric = payload.get("primary_metric")
    primary_goal = payload.get("primary_goal")
    if primary_goal not in {"maximize", "minimize"}:
        primary_goal = None

    return {
        "baseline_metrics": baseline_metrics,
        "primary_metric": str(primary_metric) if primary_metric else None,
        "primary_goal": primary_goal,
        "config": payload.get("config") if isinstance(payload.get("config"), dict) else {},
    }


def compute_metric_delta(
    result: ExperimentResult, plan: ResearchPlan
) -> Optional[float]:
    """Compute signed improvement ``delta`` (> 0 means better than baseline B0)."""
    if not result.success or not plan.baseline_metrics:
        return None

    metric_name = plan.primary_metric
    if metric_name is None:
        common = [k for k in plan.baseline_metrics if k in result.metrics]
        if len(common) == 1:
            metric_name = common[0]
        else:
            return None

    if metric_name not in result.metrics or metric_name not in plan.baseline_metrics:
        return None

    m = float(result.metrics[metric_name])
    m0 = float(plan.baseline_metrics[metric_name])
    if plan.primary_goal == "minimize":
        return m0 - m
    return m - m0


class IterationManager:
    """Orchestrate the end-to-end research loop in baseline or proposed mode."""

    def __init__(
        self,
        *,
        planner: Any,
        idea_generator: Any,
        novelty_checker: Any,
        experiment_agent: Any,
        review_agent: Any,
        selection_strategy: SelectionStrategy,
        store: Store,
        budget: Budget,
        llm_client: Any = None,
        source_path: Path = Path("benchmarks/f_mnist/train.py"),
        max_iterations: int = 3,
        ideas_per_iteration: int = 3,
        loop_mode: LoopMode = "baseline",
        auto_approve: bool = True,
        approval_callback: Optional[ApprovalCallback] = None,
    ) -> None:
        self.planner = planner
        self.idea_generator = idea_generator
        self.novelty_checker = novelty_checker
        self.experiment_agent = experiment_agent
        self.review_agent = review_agent
        self.selection_strategy = selection_strategy
        self.store = store
        self.budget = budget
        self.llm_client = llm_client
        self.source_path = Path(source_path)
        self.max_iterations = max_iterations
        self.ideas_per_iteration = ideas_per_iteration
        self.loop_mode = loop_mode
        self.auto_approve = auto_approve
        self.approval_callback = approval_callback

    def _sync_budget_llm_calls(self, fallback_increment: int = 0) -> None:
        """Sync physical LLM calls from ``llm_client.call_count`` or increment manually."""
        if self.llm_client is not None and isinstance(
            getattr(self.llm_client, "call_count", None), int
        ):
            self.budget.sync_llm_calls(self.llm_client.call_count)
        elif fallback_increment > 0:
            self.budget.record_llm_call(fallback_increment)

    def _enrich_plan_with_baseline(self, plan: ResearchPlan) -> ResearchPlan:
        """Populate missing baseline B0 metrics and primary goal from benchmark output."""
        snapshot = load_baseline_snapshot(self.source_path)
        if not snapshot:
            return plan

        updates: dict[str, Any] = {}
        if not plan.baseline_metrics and snapshot.get("baseline_metrics"):
            updates["baseline_metrics"] = snapshot["baseline_metrics"]
        if plan.primary_metric is None and snapshot.get("primary_metric"):
            updates["primary_metric"] = snapshot["primary_metric"]
        if plan.primary_goal is None and snapshot.get("primary_goal"):
            updates["primary_goal"] = snapshot["primary_goal"]

        if not updates:
            return plan
        return plan.model_copy(update=updates)

    def _request_gate_approval(
        self, gate_name: str, context: dict[str, Any]
    ) -> HumanFeedback:
        """Request Co-pilot approval via callback or interactive stdin."""
        if self.approval_callback is not None:
            return self.approval_callback(gate_name, context)

        print(f"\n[Co-pilot {gate_name}] Iteration {context.get('iteration')}:")
        if gate_name == "gate_1_hypothesis":
            ideas: list[ResearchIdea] = context.get("ideas", [])
            novelties: list[NoveltyAssessment] = context.get("novelty_assessments", [])
            nov_by_id = {n.idea_id: n for n in novelties}
            for idx, idea in enumerate(ideas, start=1):
                nov = nov_by_id.get(idea.id)
                nov_tag = f" [is_novel={nov.is_novel}]" if nov is not None else ""
                print(f"  {idx}. {idea.id}: {idea.title}{nov_tag}")
                if idea.hypothesis:
                    print(f"     hypothesis: {idea.hypothesis}")
                if idea.observable_prediction:
                    print(f"     prediction: {idea.observable_prediction}")
            prompt_msg = "Approve and proceed to experiment? [y/N]: "
        elif gate_name == "gate_2_experiment":
            result: Optional[ExperimentResult] = context.get("result")
            delta = context.get("delta")
            if result is not None:
                print(f"  idea={result.idea_id} success={result.success} metrics={result.metrics} delta={delta}")
                if result.diff_patch:
                    preview = "\n".join(result.diff_patch.splitlines()[:20])
                    print(f"  diff preview:\n{preview}")
            prompt_msg = "Approve experiment result for review? [y/N]: "
        else:
            review: Optional[Review] = context.get("review")
            delta = context.get("delta")
            if review is not None:
                print(
                    f"  idea={review.idea_id} score={review.score}/10 "
                    f"accepted={review.accepted} delta={delta}"
                )
                if review.feedback:
                    print(f"  feedback: {review.feedback}")
            prompt_msg = "Approve review and continue loop? [y/N]: "

        while True:
            answer = input(prompt_msg).strip().lower()
            if answer in {"y", "yes", "n", "no", ""}:
                break
            print("Invalid input. Please enter 'y' (yes) or 'n' (no).")
        notes = ""
        if answer not in {"y", "yes"}:
            notes = input("Optional feedback notes: ").strip()
            return HumanFeedback(gate_name=gate_name, approved=False, notes=notes)
        notes = input("Optional steering notes (press Enter to skip): ").strip()
        return HumanFeedback(gate_name=gate_name, approved=True, notes=notes)

    @staticmethod
    def _plan_with_last_iteration(
        plan: ResearchPlan,
        last_idea: Optional[ResearchIdea],
        last_result: Optional[ExperimentResult],
        last_review: Optional[Review],
        steering_notes: Optional[list[str]] = None,
    ) -> ResearchPlan:
        """Attach pure Markov-1 feedback (I_{t-1}, E_{t-1}, R_{t-1}) for 4-param baseline."""
        extra_constraints: list[str] = []
        if last_idea is not None and last_result is not None:
            review_str = (
                f"score={last_review.score:.1f}/10, feedback={last_review.feedback}"
                if last_review is not None
                else "no review"
            )
            extra_constraints.append(
                f"Previous iteration (Markov-1) [{last_idea.id}] '{last_idea.title}': "
                f"success={last_result.success}, metrics={last_result.metrics}; "
                f"review=({review_str}). Propose the next hypothesis based on this evidence."
            )
        if steering_notes:
            extra_constraints.append(
                f"Latest human Co-pilot note: {steering_notes[-1]}"
            )
        if not extra_constraints:
            return plan
        return plan.model_copy(
            update={"constraints": [*plan.constraints, *extra_constraints]}
        )

    @staticmethod
    def _plan_with_memory(
        plan: ResearchPlan,
        memory: CumulativeMemory,
        steering_notes: Optional[list[str]] = None,
    ) -> ResearchPlan:
        """Attach cumulative memory hints to plan constraints without altering objective."""
        extra_constraints: list[str] = []
        if memory.verified_insights:
            extra_constraints.append(
                "Verified insights so far: " + "; ".join(memory.verified_insights[-5:])
            )
        if memory.failed_hypotheses:
            extra_constraints.append(
                "Avoid repeating failed hypotheses: "
                + "; ".join(memory.failed_hypotheses[-5:])
            )
        if memory.dead_ends:
            extra_constraints.append(
                "Dead-end techniques to avoid: " + "; ".join(memory.dead_ends[-5:])
            )
        if steering_notes:
            extra_constraints.append(
                "Human Co-pilot steering notes: " + "; ".join(steering_notes[-3:])
            )
        if not extra_constraints:
            return plan
        return plan.model_copy(
            update={"constraints": [*plan.constraints, *extra_constraints]}
        )

    @staticmethod
    def _update_memory(
        memory: CumulativeMemory,
        idea: ResearchIdea,
        result: ExperimentResult,
        review: Review,
        delta: Optional[float] = None,
    ) -> None:
        """Update CumulativeMemory using objective delta > 0 when baseline B0 is known."""
        delta_note = f" (delta={delta:+.4f})" if delta is not None else ""
        summary = f"[{idea.id}] {idea.title}{delta_note}: {review.feedback or idea.hypothesis}"

        if delta is not None:
            is_verified = result.success and delta > 0.0
        else:
            is_verified = result.success and (
                review.accepted or review.hypothesis_confirmed
            )

        if is_verified:
            memory.verified_insights.append(summary)
            best_delta = memory.best_program_state.get("delta")
            best_score = memory.best_program_state.get("score", -1.0)
            is_new_best = (
                (delta is not None and (best_delta is None or delta >= best_delta))
                or (delta is None and review.score >= best_score)
            )
            if is_new_best:
                memory.best_program_state = {
                    "idea_id": idea.id,
                    "title": idea.title,
                    "score": review.score,
                    "delta": delta,
                    "metrics": dict(result.metrics),
                }
        else:
            if not result.success:
                reason = result.error_traceback or "Execution failed"
            elif delta is not None:
                reason = f"Non-positive improvement delta={delta:+.4f} vs baseline"
            else:
                reason = review.feedback or "Rejected by review"
            memory.failed_hypotheses.append(f"[{idea.id}] {idea.title}: {reason}")
            if not result.success or (delta is not None and delta <= 0.0):
                memory.dead_ends.append(f"{idea.title} ({reason})")

    def run(self, request: str) -> list[IterationRecord]:
        """Execute the research loop and return all saved IterationRecords."""
        if not self.budget.can_continue():
            return []

        plan: ResearchPlan = self.planner.run(request)
        self._sync_budget_llm_calls(fallback_increment=1)
        if self.loop_mode == "proposed":
            plan = self._enrich_plan_with_baseline(plan)

        records: list[IterationRecord] = []
        explored_ideas: list[ResearchIdea] = []
        all_reviews: list[Review] = []
        memory = CumulativeMemory()
        steering_notes: list[str] = []

        last_idea: Optional[ResearchIdea] = None
        last_result: Optional[ExperimentResult] = None
        last_review: Optional[Review] = None
        last_delta: Optional[float] = None

        for iteration_idx in range(1, self.max_iterations + 1):
            if not self.budget.can_continue():
                break

            if self.loop_mode == "proposed":
                active_plan = self._plan_with_memory(plan, memory, steering_notes)
            else:
                active_plan = self._plan_with_last_iteration(
                    plan, last_idea, last_result, last_review, steering_notes
                )

            raw_ideas: list[ResearchIdea] = self.idea_generator.run(
                active_plan, num_ideas=self.ideas_per_iteration
            )
            self._sync_budget_llm_calls(fallback_increment=1)

            parent_id = last_idea.id if last_idea is not None else None
            ideas = [
                idea.model_copy(
                    update={"iteration": iteration_idx, "parent_idea_id": parent_id}
                )
                for idea in raw_ideas
            ]

            novelty_assessments: list[NoveltyAssessment] = []
            for idea in ideas:
                if not self.budget.can_continue():
                    break
                assessment = self.novelty_checker.run(idea, history=explored_ideas)
                self._sync_budget_llm_calls(fallback_increment=1)
                novelty_assessments.append(assessment)

            human_feedback_list: list[HumanFeedback] = []
            if not self.auto_approve:
                gate1 = self._request_gate_approval(
                    "gate_1_hypothesis",
                    {
                        "iteration": iteration_idx,
                        "ideas": ideas,
                        "novelty_assessments": novelty_assessments,
                    },
                )
                human_feedback_list.append(gate1)
                if gate1.notes:
                    steering_notes.append(gate1.notes)
                if not gate1.approved:
                    record = IterationRecord(
                        index=iteration_idx,
                        loop_mode=self.loop_mode,
                        plan=plan,
                        memory_snapshot=(
                            memory.model_copy(deep=True)
                            if self.loop_mode == "proposed"
                            else None
                        ),
                        budget_snapshot=self.budget.to_budget_state(
                            self.max_iterations - iteration_idx
                        ),
                        ideas=ideas,
                        novelty_assessments=novelty_assessments,
                        human_feedback=human_feedback_list,
                    )
                    self.store.save(record)
                    records.append(record)
                    continue

            selected_idea = self.selection_strategy.select(
                ideas, novelty_assessments, all_reviews
            )
            if selected_idea is None:
                break

            if not self.budget.can_continue():
                break

            exp_work_dir = (
                self.store.run_dir / f"iter_{iteration_idx:03d}_{selected_idea.id}"
            )
            result: ExperimentResult = self.experiment_agent.run(
                selected_idea, self.source_path, work_dir=exp_work_dir
            )
            self.budget.record_experiment()
            self._sync_budget_llm_calls(fallback_increment=0)
            explored_ideas.append(selected_idea)

            delta = compute_metric_delta(result, plan)

            if not self.auto_approve:
                gate2 = self._request_gate_approval(
                    "gate_2_experiment",
                    {
                        "iteration": iteration_idx,
                        "idea": selected_idea,
                        "result": result,
                        "delta": delta,
                    },
                )
                human_feedback_list.append(gate2)
                if gate2.notes:
                    steering_notes.append(gate2.notes)
                if not gate2.approved:
                    record = IterationRecord(
                        index=iteration_idx,
                        loop_mode=self.loop_mode,
                        plan=plan,
                        memory_snapshot=(
                            memory.model_copy(deep=True)
                            if self.loop_mode == "proposed"
                            else None
                        ),
                        budget_snapshot=self.budget.to_budget_state(
                            self.max_iterations - iteration_idx
                        ),
                        ideas=ideas,
                        novelty_assessments=novelty_assessments,
                        results=[result],
                        human_feedback=human_feedback_list,
                    )
                    self.store.save(record)
                    records.append(record)
                    last_idea = selected_idea
                    last_result = result
                    last_review = None
                    last_delta = delta
                    continue

            if not self.budget.can_continue():
                record = IterationRecord(
                    index=iteration_idx,
                    loop_mode=self.loop_mode,
                    plan=plan,
                    memory_snapshot=(
                        memory.model_copy(deep=True)
                        if self.loop_mode == "proposed"
                        else None
                    ),
                    budget_snapshot=self.budget.to_budget_state(
                        self.max_iterations - iteration_idx
                    ),
                    ideas=ideas,
                    novelty_assessments=novelty_assessments,
                    results=[result],
                    human_feedback=human_feedback_list,
                )
                self.store.save(record)
                records.append(record)
                break

            review_kwargs: dict[str, Any] = {"idea": selected_idea, "plan": plan}
            if self.loop_mode == "baseline":
                try:
                    review: Review = self.review_agent.run(
                        result, **review_kwargs, enforce_delta_guard=False
                    )
                except TypeError:
                    review = self.review_agent.run(result, **review_kwargs)
            else:
                review = self.review_agent.run(result, **review_kwargs)
            self._sync_budget_llm_calls(fallback_increment=1)
            all_reviews.append(review)

            if not self.auto_approve:
                gate3 = self._request_gate_approval(
                    "gate_3_review",
                    {
                        "iteration": iteration_idx,
                        "idea": selected_idea,
                        "result": result,
                        "review": review,
                        "delta": delta,
                    },
                )
                human_feedback_list.append(gate3)
                if gate3.notes:
                    steering_notes.append(gate3.notes)

            if self.loop_mode == "proposed":
                self._update_memory(memory, selected_idea, result, review, delta=delta)

            last_idea = selected_idea
            last_result = result
            last_review = review
            last_delta = delta

            record = IterationRecord(
                index=iteration_idx,
                loop_mode=self.loop_mode,
                plan=plan,
                memory_snapshot=(
                    memory.model_copy(deep=True)
                    if self.loop_mode == "proposed"
                    else None
                ),
                budget_snapshot=self.budget.to_budget_state(
                    self.max_iterations - iteration_idx
                ),
                ideas=ideas,
                novelty_assessments=novelty_assessments,
                results=[result],
                reviews=[review],
                human_feedback=human_feedback_list,
            )
            self.store.save(record)
            records.append(record)

        return records
