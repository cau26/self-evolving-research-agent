"""Offline Planner contract and shared LangChain client integration tests."""

import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from src.agents.planner import PLANNER_SYSTEM_PROMPT, Planner, main
from src.core.schema import ResearchPlan
from src.llm.client import LLMClient


def sample_plan(**overrides):
    data = {
        "objective": "Cải thiện độ chính xác Fashion-MNIST trên CPU",
        "benchmark_name": "fashion_mnist",
        "baseline_metrics": {},
        "steps": ["Chạy baseline với seed cố định", "So sánh kết quả thí nghiệm"],
        "constraints": ["CPU; tối đa 120 giây mỗi thí nghiệm"],
        "max_iterations": 3,
    }
    data.update(overrides)
    return data


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(spec=LLMClient)
        self.client.structured.return_value = ResearchPlan(**sample_plan())
        self.planner = Planner(self.client)

    def test_vietnamese_request_uses_shared_structured_output(self):
        request = "Cải thiện Fashion-MNIST; chỉ dùng CPU, tối đa 2 vòng."
        plan = self.planner.run(f"  {request}\n")
        self.assertIsInstance(plan, ResearchPlan)
        self.client.structured.assert_called_once_with(
            ResearchPlan,
            f"Create the initial research plan for this request:\n\n{request}",
            model=None,
            agent_name="planner",
            system_prompt=PLANNER_SYSTEM_PROMPT,
            temperature=0.2,
        )
        self.assertEqual(plan.baseline_metrics, {})

    def test_toy_diffusion_and_explicit_baseline_survive_json_roundtrip(self):
        self.client.structured.return_value = sample_plan(
            benchmark_name="toy_diffusion",
            baseline_metrics={"kl_divergence": 1.3866},
            max_iterations=2,
        )
        plan = self.planner.run("Improve Toy Diffusion; measured baseline KL=1.3866; 2 iterations")
        restored = ResearchPlan.model_validate_json(plan.model_dump_json())
        self.assertEqual(restored.benchmark_name, "toy_diffusion")
        self.assertEqual(restored.baseline_metrics, {"kl_divergence": 1.3866})
        self.assertEqual(restored.max_iterations, 2)

    def test_invalid_requests_do_not_call_llm(self):
        for request, error in [("", ValueError), (" \n\t", ValueError), (None, TypeError), (42, TypeError)]:
            with self.subTest(request=request), self.assertRaises(error):
                self.planner.run(request)
        self.client.structured.assert_not_called()

    def test_rejects_invalid_plan_structure(self):
        self.client.structured.return_value = {"steps": ["Run baseline"]}
        with self.assertRaises(ValidationError):
            self.planner.run("Improve Fashion-MNIST")

    def test_rejects_unusable_plans(self):
        cases = [
            {"objective": " "},
            {"steps": []},
            {"steps": ["Run baseline", " "]},
            {"max_iterations": 0},
            {"max_iterations": -1},
            {"benchmark_name": "unknown_dataset"},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                self.client.structured.return_value = ResearchPlan(**sample_plan(**overrides))
                with self.assertRaises(ValueError):
                    self.planner.run("Improve the benchmark")

    def test_provider_error_is_not_replaced_by_fake_plan(self):
        self.client.structured.side_effect = RuntimeError("Provider unavailable")
        with self.assertRaisesRegex(RuntimeError, "Provider unavailable"):
            self.planner.run("Improve Fashion-MNIST")
        self.client.structured.assert_called_once()

    def test_explicit_model_override(self):
        Planner(self.client, model="test-model").run("Improve Fashion-MNIST")
        self.assertEqual(self.client.structured.call_args.kwargs["model"], "test-model")

    def test_shared_client_builds_langchain_messages_and_counts_call(self):
        # Exercise the real LLMClient.structured path; replace only the provider.
        client = LLMClient()
        chat_model = Mock()
        chat_model.with_structured_output.return_value.invoke.return_value = sample_plan()
        with patch.object(client, "get_model", return_value=chat_model):
            plan = Planner(client).run("Improve Fashion-MNIST")
        chat_model.with_structured_output.assert_called_once_with(ResearchPlan)
        messages = chat_model.with_structured_output.return_value.invoke.call_args.args[0]
        self.assertIsInstance(messages[0], SystemMessage)
        self.assertIsInstance(messages[1], HumanMessage)
        self.assertEqual(messages[0].content, PLANNER_SYSTEM_PROMPT)
        self.assertIn("Improve Fashion-MNIST", messages[1].content)
        self.assertEqual(client.call_count, 1)
        self.assertIsInstance(plan, ResearchPlan)

    def test_cli_prints_reusable_plan_json(self):
        plan = ResearchPlan(**sample_plan())
        with patch("sys.argv", ["planner", "Improve Fashion-MNIST", "--model", "test-model"]), \
             patch("src.agents.planner.Planner") as planner_cls, \
             patch("builtins.print") as output:
            planner_cls.return_value.run.return_value = plan
            self.assertEqual(main(), 0)
        planner_cls.assert_called_once_with(model="test-model")
        planner_cls.return_value.run.assert_called_once_with("Improve Fashion-MNIST")
        self.assertEqual(ResearchPlan.model_validate_json(output.call_args.args[0]), plan)


if __name__ == "__main__":
    unittest.main()
