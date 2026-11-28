"""Coordinate research iterations, budget enforcement, and persistence."""

from __future__ import annotations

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
        self.source_path = Path(source_path)
        self.max_iterations = max_iterations
        self.ideas_per_iteration = ideas_per_iteration
        self.loop_mode = loop_mode
        self.auto_approve = auto_approve
        self.approval_callback = approval_callback

    def _request_gate_approval(
        self, gate_name: str, context: dict[str, Any]
    ) -> HumanFeedback:
        """Request Co-pilot approval via callback or interactive stdin."""
        if self.approval_callback is not None:
            return self.approval_callback(gate_name, context)

        ideas: list[ResearchIdea] = context.get("ideas", [])
        print(f"\n[Co-pilot {gate_name}] Iteration {context.get('iteration')}:")
        for idx, idea in enumerate(ideas, start=1):
            print(f"  {idx}. {idea.id}: {idea.title}")
        answer = input("Approve and proceed to experiment? [y/N]: ").strip().lower()
        notes = ""
        if answer not in {"y", "yes"}:
            notes = input("Optional feedback notes: ").strip()
            return HumanFeedback(gate_name=gate_name, approved=False, notes=notes)
        return HumanFeedback(gate_name=gate_name, approved=True, notes=notes)

    @staticmethod
    def _plan_with_memory(
        plan: ResearchPlan, memory: CumulativeMemory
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
    ) -> None:
        """Update CumulativeMemory from the latest experiment and review."""
        summary = f"[{idea.id}] {idea.title}: {review.feedback or idea.hypothesis}"
        if review.accepted or (result.success and review.hypothesis_confirmed):
            memory.verified_insights.append(summary)
            best_score = memory.best_program_state.get("score", -1.0)
            if review.score >= best_score:
                memory.best_program_state = {
                    "idea_id": idea.id,
                    "title": idea.title,
                    "score": review.score,
                    "metrics": dict(result.metrics),
                }
        else:
            reason = review.feedback or result.error_traceback or "Rejected by review"
            memory.failed_hypotheses.append(f"[{idea.id}] {idea.title}: {reason}")

    def run(self, request: str) -> list[IterationRecord]:
        """Execute the research loop and return all saved IterationRecords."""
        if not self.budget.can_continue():
            return []

        plan: ResearchPlan = self.planner.run(request)
        self.budget.record_llm_call()

        records: list[IterationRecord] = []
        explored_ideas: list[ResearchIdea] = []
        all_reviews: list[Review] = []
        memory = CumulativeMemory()

        for iteration_idx in range(1, self.max_iterations + 1):
            if not self.budget.can_continue():
                break

            active_plan = (
                self._plan_with_memory(plan, memory)
                if self.loop_mode == "proposed"
                else plan
            )
            ideas: list[ResearchIdea] = self.idea_generator.run(
                active_plan, num_ideas=self.ideas_per_iteration
            )
            self.budget.record_llm_call()

            novelty_assessments: list[NoveltyAssessment] = []
            for idea in ideas:
                if not self.budget.can_continue():
                    break
                assessment = self.novelty_checker.run(idea, history=explored_ideas)
                self.budget.record_llm_call()
                novelty_assessments.append(assessment)

            human_feedback_list: list[HumanFeedback] = []
            if not self.auto_approve:
                feedback = self._request_gate_approval(
                    "gate_1_hypothesis",
                    {
                        "iteration": iteration_idx,
                        "ideas": ideas,
                        "novelty_assessments": novelty_assessments,
                    },
                )
                human_feedback_list.append(feedback)
                if not feedback.approved:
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

            exp_work_dir = self.store.run_dir / f"iter_{iteration_idx:03d}_{selected_idea.id}"
            result: ExperimentResult = self.experiment_agent.run(
                selected_idea, self.source_path, work_dir=exp_work_dir
            )
            self.budget.record_experiment()
            explored_ideas.append(selected_idea)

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

            review: Review = self.review_agent.run(
                result, idea=selected_idea, plan=plan
            )
            self.budget.record_llm_call()
            all_reviews.append(review)

            if self.loop_mode == "proposed":
                self._update_memory(memory, selected_idea, result, review)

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
