"""Unit tests for ReviewAgent using an offline mock structured LLM."""

from __future__ import annotations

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

    def test_rejects_non_experiment_result(self) -> None:
        mock_llm = _MockStructuredLLM(Review(idea_id="x"))
        agent = ReviewAgent(llm=mock_llm)
        with self.assertRaises(TypeError):
            agent.run("not a result")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
