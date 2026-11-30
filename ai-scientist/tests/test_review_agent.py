"""Unit tests for ReviewAgent using an offline mock structured LLM."""

from __future__ import annotations

import json
import unittest

from src.agents.review_agent import ReviewAgent
from src.core.schema import ExperimentResult, ResearchIdea, ResearchPlan, Review


class _MockStructuredLLM:
    def __init__(self, review_to_return: Review) -> None:
        self.review_to_return = review_to_return
        self.calls: list[dict[str, object]] = []

    def structured(
        self,
        schema_cls,
        prompt: str,
        *,
        model=None,
        agent_name=None,
        system_prompt=None,
        temperature=0.2,
    ):
        self.calls.append(
            {
                "schema_cls": schema_cls,
                "prompt": prompt,
                "model": model,
                "agent_name": agent_name,
                "system_prompt": system_prompt,
                "temperature": temperature,
            }
        )
        return self.review_to_return


class ReviewAgentTests(unittest.TestCase):
    def test_successful_experiment_binds_idea_id_and_context(self) -> None:
        mock_llm = _MockStructuredLLM(
            Review(
                idea_id="wrong_id_from_llm",
                score=8.5,
                feedback="Accuracy improved over baseline.",
                accepted=True,
                score_soundness=4.5,
                score_novelty=4.0,
                hypothesis_confirmed=True,
                suggested_next_steps="Test on larger epoch count.",
            )
        )
        agent = ReviewAgent(llm=mock_llm, model="mock-model")
        result = ExperimentResult(
            idea_id="idea_001",
            success=True,
            metrics={"accuracy": 0.91, "loss": 0.25},
            logs="epoch 5 acc=0.91",
            execution_time_seconds=12.3,
        )
        idea = ResearchIdea(
            id="idea_001",
            title="Label smoothing",
            hypothesis="Label smoothing improves generalization.",
            observable_prediction="+1% accuracy",
        )
        plan = ResearchPlan(
            objective="Improve Fashion-MNIST accuracy",
            benchmark_name="fashion_mnist",
            baseline_metrics={"accuracy": 0.88},
            steps=["Run baseline", "Test idea"],
        )

        review = agent.run(result, idea=idea, plan=plan)

        self.assertEqual(review.idea_id, "idea_001")
        self.assertTrue(review.accepted)
        self.assertTrue(review.hypothesis_confirmed)
        self.assertAlmostEqual(review.score, 8.5)
        self.assertEqual(len(mock_llm.calls), 1)
        self.assertEqual(mock_llm.calls[0]["agent_name"], "review_agent")
        self.assertEqual(mock_llm.calls[0]["model"], "mock-model")
        self.assertIn("Label smoothing", str(mock_llm.calls[0]["prompt"]))
        self.assertIn("fashion_mnist", str(mock_llm.calls[0]["prompt"]))

    def test_failed_experiment_enforces_low_score_and_non_acceptance(self) -> None:
        # Even if the mock LLM optimistically returns high score/accepted=True,
        # ReviewAgent must enforce failure invariants when result.success is False.
        mock_llm = _MockStructuredLLM(
            Review(
                idea_id="idea_fail",
                score=9.0,
                feedback="Crash during training.",
                accepted=True,
                score_soundness=4.0,
                score_novelty=3.0,
                hypothesis_confirmed=True,
                suggested_next_steps="",
            )
        )
        agent = ReviewAgent(llm=mock_llm)
        result = ExperimentResult(
            idea_id="idea_fail",
            success=False,
            logs="Traceback...",
            error_traceback="RuntimeError: shape mismatch",
        )

        review = agent.run(result)

        self.assertEqual(review.idea_id, "idea_fail")
        self.assertFalse(review.accepted)
        self.assertFalse(review.hypothesis_confirmed)
        self.assertLessEqual(review.score, 4.0)
        self.assertTrue(review.suggested_next_steps.strip())

    def test_includes_diff_patch_baseline_and_computed_delta_in_prompt(self) -> None:
        mock_llm = _MockStructuredLLM(
            Review(
                idea_id="idea_002",
                score=8.2,
                feedback="Increased epochs improved test_accuracy over baseline.",
                accepted=True,
                score_soundness=4.5,
                score_novelty=3.5,
                hypothesis_confirmed=True,
                suggested_next_steps="Try CosineAnnealingLR next.",
            )
        )
        agent = ReviewAgent(llm=mock_llm)
        diff = "--- a/train.py\n+++ b/train.py\n-    epochs = 1\n+    epochs = 3\n"
        result = ExperimentResult(
            idea_id="idea_002",
            success=True,
            metrics={"train_loss": 0.62, "test_loss": 0.58, "test_accuracy": 0.78},
            diff_patch=diff,
            logs="done",
            execution_time_seconds=2.5,
        )
        plan = ResearchPlan(
            objective="Improve Fashion-MNIST test accuracy",
            benchmark_name="fashion_mnist",
            baseline_metrics={
                "train_loss": 1.6683,
                "test_loss": 0.9683,
                "test_accuracy": 0.688,
            },
            primary_metric="test_accuracy",
            primary_goal="maximize",
        )

        review = agent.run(result, plan=plan)

        self.assertTrue(review.accepted)
        self.assertTrue(review.hypothesis_confirmed)
        self.assertAlmostEqual(review.score, 8.2)
        sent_payload = json.loads(str(mock_llm.calls[0]["prompt"]).split("\n\n", 1)[1])
        self.assertEqual(sent_payload["experiment_result"]["diff_patch"], diff)
        comparison = sent_payload["baseline_comparison"]
        self.assertEqual(comparison["primary_metric"], "test_accuracy")
        self.assertEqual(comparison["primary_goal"], "maximize")
        self.assertAlmostEqual(comparison["delta"], 0.78 - 0.688, places=6)
        self.assertTrue(comparison["improved_over_baseline"])

    def test_negative_delta_enforces_rejection_and_caps_score_at_five(self) -> None:
        # Even if the LLM optimistically scores 7.5/10 and accepts a degraded run,
        # ReviewAgent must force hypothesis_confirmed=False, accepted=False, score <= 5.0.
        mock_llm = _MockStructuredLLM(
            Review(
                idea_id="idea_regress",
                score=7.5,
                feedback="Clean implementation of dropout.",
                accepted=True,
                score_soundness=4.0,
                score_novelty=4.0,
                hypothesis_confirmed=True,
                suggested_next_steps="",
            )
        )
        agent = ReviewAgent(llm=mock_llm)
        result = ExperimentResult(
            idea_id="idea_regress",
            success=True,
            metrics={"test_accuracy": 0.640},
            diff_patch="--- a/train.py\n+++ b/train.py\n+nn.Dropout(0.5)\n",
        )
        plan = ResearchPlan(
            objective="Improve Fashion-MNIST",
            benchmark_name="fashion_mnist",
            baseline_metrics={"test_accuracy": 0.688},
            primary_metric="test_accuracy",
            primary_goal="maximize",
        )

        review = agent.run(result, plan=plan)

        self.assertFalse(review.hypothesis_confirmed)
        self.assertFalse(review.accepted)
        self.assertLessEqual(review.score, 5.0)
        self.assertAlmostEqual(review.score, 5.0)
        self.assertTrue(review.suggested_next_steps.strip())

    def test_zero_delta_and_minimize_goal_enforce_invariants(self) -> None:
        optimistic = Review(
            idea_id="idea_min",
            score=8.0,
            feedback="Model ran smoothly.",
            accepted=True,
            score_soundness=4.0,
            score_novelty=3.5,
            hypothesis_confirmed=True,
            suggested_next_steps="Continue tuning.",
        )
        plan_min = ResearchPlan(
            objective="Reduce KL divergence on Toy Diffusion 2D",
            benchmark_name="toy_diffusion",
            baseline_metrics={"kl_divergence": 1.3866, "val_loss": 0.4159},
            primary_metric="kl_divergence",
            primary_goal="minimize",
        )

        # Case 1: worse KL (higher value => delta < 0) must be rejected & capped <= 5.0
        worse = ExperimentResult(
            idea_id="idea_kl_worse",
            success=True,
            metrics={"kl_divergence": 1.5200, "val_loss": 0.43},
        )
        review_worse = ReviewAgent(llm=_MockStructuredLLM(optimistic)).run(worse, plan=plan_min)
        self.assertFalse(review_worse.accepted)
        self.assertFalse(review_worse.hypothesis_confirmed)
        self.assertLessEqual(review_worse.score, 5.0)

        # Case 2: exact tie (delta == 0.0) must also be rejected & capped <= 5.0
        tied = ExperimentResult(
            idea_id="idea_kl_tie",
            success=True,
            metrics={"kl_divergence": 1.3866, "val_loss": 0.4159},
        )
        review_tied = ReviewAgent(llm=_MockStructuredLLM(optimistic)).run(tied, plan=plan_min)
        self.assertFalse(review_tied.accepted)
        self.assertFalse(review_tied.hypothesis_confirmed)
        self.assertLessEqual(review_tied.score, 5.0)

        # Case 3: better KL (lower value => delta > 0) keeps positive review
        better = ExperimentResult(
            idea_id="idea_kl_better",
            success=True,
            metrics={"kl_divergence": 1.1000, "val_loss": 0.35},
        )
        review_better = ReviewAgent(llm=_MockStructuredLLM(optimistic)).run(better, plan=plan_min)
        self.assertTrue(review_better.accepted)
        self.assertTrue(review_better.hypothesis_confirmed)
        self.assertAlmostEqual(review_better.score, 8.0)

    def test_explicit_delta_and_baseline_metrics_override_and_validation(self) -> None:
        mock_llm = _MockStructuredLLM(
            Review(
                idea_id="idea_explicit",
                score=7.8,
                feedback="Looks reasonable.",
                accepted=True,
                hypothesis_confirmed=True,
                suggested_next_steps="Try another schedule.",
            )
        )
        agent = ReviewAgent(llm=mock_llm)
        result = ExperimentResult(
            idea_id="idea_explicit",
            success=True,
            metrics={"test_accuracy": 0.68},
        )

        review = agent.run(
            result,
            baseline_metrics={"test_accuracy": 0.688},
            delta=-0.008,
        )

        self.assertFalse(review.accepted)
        self.assertFalse(review.hypothesis_confirmed)
        self.assertAlmostEqual(review.score, 5.0)
        sent_payload = json.loads(str(mock_llm.calls[0]["prompt"]).split("\n\n", 1)[1])
        self.assertAlmostEqual(sent_payload["baseline_comparison"]["delta"], -0.008, places=6)

        with self.assertRaises(TypeError):
            agent.run(result, delta=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            agent.run(result, baseline_metrics="invalid")  # type: ignore[arg-type]

    def test_rejects_non_experiment_result(self) -> None:
        mock_llm = _MockStructuredLLM(Review(idea_id="x"))
        agent = ReviewAgent(llm=mock_llm)
        with self.assertRaises(TypeError):
            agent.run("not a result")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
