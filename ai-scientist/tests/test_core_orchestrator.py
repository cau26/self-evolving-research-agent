"""Unit tests for Budget, Store, SelectionStrategy, IterationManager, and CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.core.budget import Budget
from src.core.iteration_manager import (
    IterationManager,
    compute_metric_delta,
    load_baseline_snapshot,
)
from src.core.schema import (
    ExperimentResult,
    HumanFeedback,
    IterationRecord,
    NoveltyAssessment,
    ResearchIdea,
    ResearchPlan,
    Review,
    TreeNode,
)
from src.core.selection_strategy import SelectionStrategy
from src.core.store import Store
from src.main import build_parser, main as cli_main


def _make_idea(idea_id: str, title: str = "Idea") -> ResearchIdea:
    return ResearchIdea(
        id=idea_id,
        title=f"{title} {idea_id}",
        hypothesis=f"Hypothesis for {idea_id}",
        rationale="Sound rationale",
        observable_prediction="+1% accuracy",
        code_changes_plan="Update train.py",
    )


class _StubPlanner:
    def __init__(self, plan: ResearchPlan) -> None:
        self.plan = plan
        self.calls: list[str] = []

    def run(self, request: str) -> ResearchPlan:
        self.calls.append(request)
        return self.plan


class _StubIdeaGenerator:
    def __init__(self, batches: list[list[ResearchIdea]]) -> None:
        self.batches = list(batches)
        self.plans_seen: list[ResearchPlan] = []

    def run(self, plan: ResearchPlan, *, num_ideas: int = 3) -> list[ResearchIdea]:
        self.plans_seen.append(plan)
        if not self.batches:
            return []
        return self.batches.pop(0)[:num_ideas]


class _StubNoveltyChecker:
    def __init__(self, novel_ids: set[str]) -> None:
        self.novel_ids = novel_ids
        self.histories: list[list[str]] = []

    def run(
        self, idea: ResearchIdea, history: list[ResearchIdea] | None = None
    ) -> NoveltyAssessment:
        self.histories.append([item.id for item in (history or [])])
        return NoveltyAssessment(
            idea_id=idea.id,
            is_novel=idea.id in self.novel_ids,
            rationale="Checked against mock history",
        )


class _StubExperimentAgent:
    def __init__(self, results_by_id: dict[str, ExperimentResult] | None = None) -> None:
        self.results_by_id = results_by_id or {}
        self.executed_ids: list[str] = []

    def run(
        self,
        idea: ResearchIdea,
        source_path: Path,
        work_dir: Path | None = None,
    ) -> ExperimentResult:
        self.executed_ids.append(idea.id)
        if idea.id in self.results_by_id:
            return self.results_by_id[idea.id]
        return ExperimentResult(
            idea_id=idea.id,
            success=True,
            metrics={"accuracy": 0.90},
            logs="ok",
        )


class _StubReviewAgent:
    def __init__(self, accepted: bool = True, score: float = 8.0) -> None:
        self.accepted = accepted
        self.score = score
        self.reviewed_ids: list[str] = []

    def run(
        self,
        result: ExperimentResult,
        idea: ResearchIdea | None = None,
        plan: ResearchPlan | None = None,
    ) -> Review:
        self.reviewed_ids.append(result.idea_id)
        return Review(
            idea_id=result.idea_id,
            score=self.score if result.success else 2.5,
            feedback="Solid improvement" if result.success else "Execution failed",
            accepted=self.accepted and result.success,
            score_soundness=4.0 if result.success else 1.5,
            score_novelty=4.0,
            hypothesis_confirmed=self.accepted and result.success,
            suggested_next_steps="Proceed",
        )


class BudgetTests(unittest.TestCase):
    def test_can_continue_enforces_both_limits(self) -> None:
        budget = Budget(max_llm_calls=3, max_experiments=2)
        self.assertTrue(budget.can_continue())

        budget.record_llm_call(2)
        budget.record_experiment(1)
        self.assertTrue(budget.can_continue())

        budget.record_llm_call(1)
        self.assertFalse(budget.can_continue())

        budget2 = Budget(max_llm_calls=10, max_experiments=1)
        budget2.record_experiment(1)
        self.assertFalse(budget2.can_continue())

    def test_to_budget_state_and_negative_validation(self) -> None:
        budget = Budget(max_llm_calls=5, max_experiments=2)
        state = budget.to_budget_state(remaining_iterations=2)
        self.assertEqual(state.remaining_iterations, 2)
        self.assertEqual(budget.to_budget_state(-1).remaining_iterations, 0)

        with self.assertRaises(ValueError):
            budget.record_llm_call(-1)
        with self.assertRaises(ValueError):
            budget.record_experiment(-1)
        with self.assertRaises(ValueError):
            budget.sync_llm_calls(-1)

    def test_sync_llm_calls_and_budget_state_fields(self) -> None:
        budget = Budget(max_llm_calls=20, max_experiments=5)
        budget.sync_llm_calls(7)
        budget.record_experiment(2)
        state = budget.to_budget_state(remaining_iterations=1)
        self.assertEqual(state.llm_calls_used, 7)
        self.assertEqual(state.experiments_used, 2)
        self.assertEqual(state.max_llm_calls, 20)
        self.assertEqual(state.max_experiments, 5)


class StoreTests(unittest.TestCase):
    def test_save_and_load_history_ordered_by_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "run_01")
            self.assertEqual(store.load_history(), [])

            plan = ResearchPlan(objective="Test", steps=["Step 1"])
            store.save(IterationRecord(index=2, loop_mode="baseline", plan=plan))
            store.save(IterationRecord(index=1, loop_mode="baseline", plan=plan))

            history = store.load_history()
            self.assertEqual([r.index for r in history], [1, 2])
            self.assertTrue((store.run_dir / "iteration_001.json").exists())
            self.assertTrue((store.run_dir / "iteration_002.json").exists())

    def test_save_and_load_tree_nodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            node = TreeNode(node_id="node_001", idea=_make_idea("idea_1"))
            store.save_tree_node(node)
            loaded = store.load_tree_nodes()
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].node_id, "node_001")


class SelectionStrategyTests(unittest.TestCase):
    def test_prioritizes_novel_and_skips_reviewed(self) -> None:
        strategy = SelectionStrategy()
        ideas = [_make_idea("a"), _make_idea("b"), _make_idea("c")]
        novelty = [
            NoveltyAssessment(idea_id="a", is_novel=False, rationale="old"),
            NoveltyAssessment(idea_id="b", is_novel=True, rationale="new"),
            NoveltyAssessment(idea_id="c", is_novel=True, rationale="new"),
        ]
        reviews = [Review(idea_id="b", score=7.0)]

        selected = strategy.select(ideas, novelty, reviews)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.id, "c")

    def test_fallback_to_first_unreviewed_and_none_when_exhausted(self) -> None:
        strategy = SelectionStrategy()
        ideas = [_make_idea("a"), _make_idea("b")]
        novelty = [
            NoveltyAssessment(idea_id="a", is_novel=False, rationale="old"),
            NoveltyAssessment(idea_id="b", is_novel=False, rationale="old"),
        ]

        selected = strategy.select(ideas, novelty, [])
        self.assertIsNotNone(selected)
        self.assertEqual(selected.id, "a")

        all_reviewed = [Review(idea_id="a"), Review(idea_id="b")]
        self.assertIsNone(strategy.select(ideas, novelty, all_reviewed))
        self.assertIsNone(strategy.select([], [], []))

    def test_selection_modes_and_validation(self) -> None:
        strategy = SelectionStrategy(mode="highest_score")
        incomplete = ResearchIdea(
            id="weak", title="Weak", hypothesis="H1", observable_prediction="", code_changes_plan=""
        )
        complete = _make_idea("strong")
        novelty = [
            NoveltyAssessment(idea_id="weak", is_novel=True, rationale="ok"),
            NoveltyAssessment(idea_id="strong", is_novel=True, rationale="ok"),
        ]
        selected = strategy.select([incomplete, complete], novelty, [])
        self.assertIsNotNone(selected)
        self.assertEqual(selected.id, "strong")

        with self.assertRaises(ValueError):
            SelectionStrategy(mode="unknown_mode")


class IterationManagerTests(unittest.TestCase):
    def test_end_to_end_baseline_loop_persists_records(self) -> None:
        plan = ResearchPlan(objective="Improve Fashion-MNIST", steps=["Baseline", "Tune"])
        batch1 = [_make_idea("i1"), _make_idea("i2")]
        batch2 = [_make_idea("i3"), _make_idea("i4")]

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "run")
            budget = Budget(max_llm_calls=30, max_experiments=5)
            exp_agent = _StubExperimentAgent()
            review_agent = _StubReviewAgent()

            manager = IterationManager(
                planner=_StubPlanner(plan),
                idea_generator=_StubIdeaGenerator([batch1, batch2]),
                novelty_checker=_StubNoveltyChecker(novel_ids={"i2", "i3"}),
                experiment_agent=exp_agent,
                review_agent=review_agent,
                selection_strategy=SelectionStrategy(),
                store=store,
                budget=budget,
                max_iterations=2,
                ideas_per_iteration=2,
                loop_mode="baseline",
            )

            records = manager.run("Improve Fashion-MNIST")

            self.assertEqual(len(records), 2)
            self.assertEqual(exp_agent.executed_ids, ["i2", "i3"])
            self.assertEqual(review_agent.reviewed_ids, ["i2", "i3"])
            self.assertEqual(budget.experiments_used, 2)
            self.assertGreater(budget.llm_calls_used, 0)
            loaded = store.load_history()
            self.assertEqual(len(loaded), 2)
            self.assertIsNone(loaded[0].memory_snapshot)

    def test_proposed_mode_updates_cumulative_memory(self) -> None:
        plan = ResearchPlan(objective="Improve Diffusion", benchmark_name="toy_diffusion", steps=["Run"])
        batch1 = [_make_idea("p1")]
        batch2 = [_make_idea("p2")]
        idea_gen = _StubIdeaGenerator([batch1, batch2])

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "run_proposed")
            manager = IterationManager(
                planner=_StubPlanner(plan),
                idea_generator=idea_gen,
                novelty_checker=_StubNoveltyChecker(novel_ids={"p1", "p2"}),
                experiment_agent=_StubExperimentAgent(),
                review_agent=_StubReviewAgent(accepted=True, score=8.2),
                selection_strategy=SelectionStrategy(),
                store=store,
                budget=Budget(max_llm_calls=30, max_experiments=5),
                max_iterations=2,
                ideas_per_iteration=1,
                loop_mode="proposed",
            )

            records = manager.run("Improve Diffusion")
            self.assertEqual(len(records), 2)
            self.assertIsNotNone(records[0].memory_snapshot)
            self.assertEqual(len(records[0].memory_snapshot.verified_insights), 1)
            # Second iteration should receive memory hint in constraints while preserving objective.
            self.assertEqual(idea_gen.plans_seen[1].objective, plan.objective)
            self.assertTrue(
                any("Verified insights" in c for c in idea_gen.plans_seen[1].constraints)
            )

    def test_stops_when_budget_exhausted_or_no_ideas_selected(self) -> None:
        plan = ResearchPlan(objective="Test stop", steps=["Step"])
        with tempfile.TemporaryDirectory() as tmp:
            # Case 1: Zero budget stops immediately.
            manager_no_budget = IterationManager(
                planner=_StubPlanner(plan),
                idea_generator=_StubIdeaGenerator([[_make_idea("x1")]]),
                novelty_checker=_StubNoveltyChecker(novel_ids={"x1"}),
                experiment_agent=_StubExperimentAgent(),
                review_agent=_StubReviewAgent(),
                selection_strategy=SelectionStrategy(),
                store=Store(Path(tmp) / "empty_budget"),
                budget=Budget(max_llm_calls=0, max_experiments=1),
                max_iterations=3,
            )
            self.assertEqual(manager_no_budget.run("Test stop"), [])

            # Case 2: No ideas returned -> SelectionStrategy returns None -> loop stops.
            manager_no_ideas = IterationManager(
                planner=_StubPlanner(plan),
                idea_generator=_StubIdeaGenerator([[]]),
                novelty_checker=_StubNoveltyChecker(novel_ids=set()),
                experiment_agent=_StubExperimentAgent(),
                review_agent=_StubReviewAgent(),
                selection_strategy=SelectionStrategy(),
                store=Store(Path(tmp) / "no_ideas"),
                budget=Budget(max_llm_calls=10, max_experiments=2),
                max_iterations=3,
                ideas_per_iteration=1,
            )
            self.assertEqual(manager_no_ideas.run("Test stop"), [])

    def test_copilot_gate_rejection_skips_experiment(self) -> None:
        plan = ResearchPlan(objective="Test gate", steps=["Step"])
        exp_agent = _StubExperimentAgent()

        def reject_gate(gate_name: str, _ctx: dict) -> HumanFeedback:
            return HumanFeedback(gate_name="gate_1_hypothesis", approved=False, notes="Need better idea")

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "gate")
            manager = IterationManager(
                planner=_StubPlanner(plan),
                idea_generator=_StubIdeaGenerator([[_make_idea("g1")]]),
                novelty_checker=_StubNoveltyChecker(novel_ids={"g1"}),
                experiment_agent=exp_agent,
                review_agent=_StubReviewAgent(),
                selection_strategy=SelectionStrategy(),
                store=store,
                budget=Budget(max_llm_calls=10, max_experiments=2),
                max_iterations=1,
                ideas_per_iteration=1,
                auto_approve=False,
                approval_callback=reject_gate,
            )

            records = manager.run("Test gate")
            self.assertEqual(len(records), 1)
            self.assertEqual(exp_agent.executed_ids, [])
            self.assertEqual(records[0].results, [])
            self.assertFalse(records[0].human_feedback[0].approved)

    def test_baseline_autoload_markov_feedback_and_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bench_dir = Path(tmp) / "f_mnist"
            (bench_dir / "baseline_out").mkdir(parents=True)
            (bench_dir / "train.py").write_text("print('ok')", encoding="utf-8")
            (bench_dir / "baseline_out" / "metrics.json").write_text(
                json.dumps(
                    {
                        "primary_metric": "test_accuracy",
                        "primary_goal": "maximize",
                        "metrics": {"test_accuracy": 0.688, "train_loss": 1.668},
                    }
                ),
                encoding="utf-8",
            )

            snap = load_baseline_snapshot(bench_dir / "train.py")
            self.assertEqual(snap["primary_metric"], "test_accuracy")
            self.assertEqual(snap["primary_goal"], "maximize")

            plan = ResearchPlan(objective="Improve F-MNIST", steps=["Run"])
            idea_gen = _StubIdeaGenerator([[_make_idea("b1")], [_make_idea("b2")]])
            exp_agent = _StubExperimentAgent(
                {
                    "b1": ExperimentResult(
                        idea_id="b1", success=True, metrics={"test_accuracy": 0.612}
                    ),
                    "b2": ExperimentResult(
                        idea_id="b2", success=True, metrics={"test_accuracy": 0.750}
                    ),
                }
            )
            manager = IterationManager(
                planner=_StubPlanner(plan),
                idea_generator=idea_gen,
                novelty_checker=_StubNoveltyChecker(novel_ids={"b1", "b2"}),
                experiment_agent=exp_agent,
                review_agent=_StubReviewAgent(accepted=True, score=7.5),
                selection_strategy=SelectionStrategy(),
                store=Store(Path(tmp) / "run_b"),
                budget=Budget(max_llm_calls=30, max_experiments=5),
                source_path=bench_dir / "train.py",
                max_iterations=2,
                ideas_per_iteration=1,
                loop_mode="baseline",
            )

            records = manager.run("Improve F-MNIST")
            self.assertEqual(len(records), 2)
            # Pure 4-param baseline does NOT inject B0 / G into plan
            self.assertEqual(records[0].plan.baseline_metrics, {})
            self.assertIsNone(records[0].plan.primary_metric)
            self.assertIsNone(records[0].plan.primary_goal)
            # Lineage updated per iteration
            self.assertEqual(records[0].ideas[0].iteration, 1)
            self.assertIsNone(records[0].ideas[0].parent_idea_id)
            self.assertEqual(records[1].ideas[0].iteration, 2)
            self.assertEqual(records[1].ideas[0].parent_idea_id, "b1")
            # Iteration 2 in baseline mode receives Markov-1 previous iteration feedback
            self.assertTrue(
                any("Previous iteration (Markov-1)" in c for c in idea_gen.plans_seen[1].constraints)
            )
            # Proposed mode DOES enrich plan with B0 and primary_goal (G)
            proposed_mgr = IterationManager(
                planner=_StubPlanner(plan),
                idea_generator=_StubIdeaGenerator([[_make_idea("b1")]]),
                novelty_checker=_StubNoveltyChecker(novel_ids={"b1"}),
                experiment_agent=exp_agent,
                review_agent=_StubReviewAgent(accepted=True, score=7.5),
                selection_strategy=SelectionStrategy(),
                store=Store(Path(tmp) / "run_p_enrich"),
                budget=Budget(max_llm_calls=30, max_experiments=5),
                source_path=bench_dir / "train.py",
                max_iterations=1,
                ideas_per_iteration=1,
                loop_mode="proposed",
            )
            proposed_records = proposed_mgr.run("Improve F-MNIST")
            self.assertEqual(proposed_records[0].plan.baseline_metrics["test_accuracy"], 0.688)
            self.assertEqual(proposed_records[0].plan.primary_metric, "test_accuracy")
            self.assertEqual(proposed_records[0].plan.primary_goal, "maximize")
            # Delta computation check for maximize and minimize
            self.assertAlmostEqual(
                compute_metric_delta(proposed_records[0].results[0], proposed_records[0].plan), -0.076, places=4
            )
            min_plan = ResearchPlan(
                objective="Reduce KL",
                primary_metric="kl_divergence",
                primary_goal="minimize",
                baseline_metrics={"kl_divergence": 1.387},
            )
            self.assertAlmostEqual(
                compute_metric_delta(
                    ExperimentResult(idea_id="t1", success=True, metrics={"kl_divergence": 1.314}),
                    min_plan,
                ),
                0.073,
                places=4,
            )

    def test_proposed_memory_enforces_positive_delta_and_budget_sync(self) -> None:
        class _CountingLLM:
            def __init__(self) -> None:
                self.call_count = 0

        llm = _CountingLLM()

        class _CountingExperiment(_StubExperimentAgent):
            def run(self, idea: ResearchIdea, source_path: Path, work_dir: Path | None = None) -> ExperimentResult:
                llm.call_count += 3  # Simulate 1 initial + 2 repairs inside ExperimentAgent
                return super().run(idea, source_path, work_dir=work_dir)

        class _CountingPlanner(_StubPlanner):
            def run(self, request: str) -> ResearchPlan:
                llm.call_count += 1
                return super().run(request)

        plan = ResearchPlan(
            objective="Improve F-MNIST",
            primary_metric="test_accuracy",
            primary_goal="maximize",
            baseline_metrics={"test_accuracy": 0.688},
            steps=["Run"],
        )
        exp_agent = _CountingExperiment(
            {
                "neg": ExperimentResult(
                    idea_id="neg", success=True, metrics={"test_accuracy": 0.612}
                ),
                "pos": ExperimentResult(
                    idea_id="pos", success=True, metrics={"test_accuracy": 0.740}
                ),
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            budget = Budget(max_llm_calls=30, max_experiments=5)
            manager = IterationManager(
                planner=_CountingPlanner(plan),
                idea_generator=_StubIdeaGenerator([[_make_idea("neg")], [_make_idea("pos")]]),
                novelty_checker=_StubNoveltyChecker(novel_ids={"neg", "pos"}),
                experiment_agent=exp_agent,
                review_agent=_StubReviewAgent(accepted=True, score=7.5),
                selection_strategy=SelectionStrategy(),
                store=Store(Path(tmp) / "run_p"),
                budget=budget,
                llm_client=llm,
                max_iterations=2,
                ideas_per_iteration=1,
                loop_mode="proposed",
            )

            records = manager.run("Improve F-MNIST")
            # Round 1 had delta = -0.076: must go to failed_hypotheses & dead_ends even though review.accepted=True!
            self.assertEqual(len(records[0].memory_snapshot.verified_insights), 0)
            self.assertEqual(len(records[0].memory_snapshot.failed_hypotheses), 1)
            self.assertEqual(len(records[0].memory_snapshot.dead_ends), 1)
            # Round 2 had delta = +0.052: must go to verified_insights!
            self.assertEqual(len(records[1].memory_snapshot.verified_insights), 1)
            self.assertEqual(records[1].memory_snapshot.best_program_state["idea_id"], "pos")
            # Budget synced directly with llm.call_count (1 planner + 3 exp1 + 3 exp2 = 7)
            self.assertEqual(budget.llm_calls_used, 7)
            self.assertEqual(records[1].budget_snapshot.llm_calls_used, 7)
            self.assertEqual(records[1].budget_snapshot.experiments_used, 2)

    def test_copilot_gate_2_and_gate_3_flow(self) -> None:
        plan = ResearchPlan(objective="Test gates 2 & 3", steps=["Step"])
        review_agent = _StubReviewAgent()
        idea_gen = _StubIdeaGenerator([[_make_idea("g1")], [_make_idea("g2")]])
        seen_gates: list[str] = []

        def callback(gate_name: str, ctx: dict) -> HumanFeedback:
            seen_gates.append(gate_name)
            if gate_name == "gate_2_experiment" and ctx["iteration"] == 1:
                return HumanFeedback(gate_name=gate_name, approved=False, notes="Skip review for iter 1")
            if gate_name == "gate_3_review":
                return HumanFeedback(gate_name=gate_name, approved=True, notes="Focus on epochs")
            return HumanFeedback(gate_name=gate_name, approved=True, notes="")

        with tempfile.TemporaryDirectory() as tmp:
            manager = IterationManager(
                planner=_StubPlanner(plan),
                idea_generator=idea_gen,
                novelty_checker=_StubNoveltyChecker(novel_ids={"g1", "g2"}),
                experiment_agent=_StubExperimentAgent(),
                review_agent=review_agent,
                selection_strategy=SelectionStrategy(),
                store=Store(Path(tmp) / "gates"),
                budget=Budget(max_llm_calls=30, max_experiments=5),
                max_iterations=2,
                ideas_per_iteration=1,
                loop_mode="proposed",
                auto_approve=False,
                approval_callback=callback,
            )

            records = manager.run("Test gates 2 & 3")
            self.assertEqual(len(records), 2)
            # Iter 1 rejected at Gate 2 -> skipped review
            self.assertEqual(records[0].reviews, [])
            # Iter 2 passed Gate 1, Gate 2, Gate 3 -> reviewed
            self.assertEqual(review_agent.reviewed_ids, ["g2"])
            self.assertIn("gate_2_experiment", seen_gates)
            self.assertIn("gate_3_review", seen_gates)
            # Steering notes from iter 1 gate 2 reached iter 2 constraints
            self.assertTrue(
                any("Skip review for iter 1" in c for c in idea_gen.plans_seen[1].constraints)
            )


class CliTests(unittest.TestCase):
    def test_cli_parses_arguments_and_invokes_manager(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "--request",
                "Improve Fashion-MNIST",
                "--loop-mode",
                "proposed",
                "--max-iterations",
                "2",
                "--interactive",
            ]
        )
        self.assertEqual(args.request, "Improve Fashion-MNIST")
        self.assertEqual(args.loop_mode, "proposed")
        self.assertEqual(args.max_iterations, 2)
        self.assertTrue(args.interactive)

        plan = ResearchPlan(objective="Improve Fashion-MNIST", steps=["Baseline"])
        fake_records = [IterationRecord(index=1, loop_mode="proposed", plan=plan)]
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.main.IterationManager.run", return_value=fake_records) as mocked_run:
                exit_code = cli_main(
                    [
                        "--request",
                        "Improve Fashion-MNIST",
                        "--run-dir",
                        tmp,
                        "--max-iterations",
                        "1",
                    ]
                )
        self.assertEqual(exit_code, 0)
        mocked_run.assert_called_once_with("Improve Fashion-MNIST")


if __name__ == "__main__":
    unittest.main()
