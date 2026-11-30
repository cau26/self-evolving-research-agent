"""Offline idea-generation contracts and Planner-to-generator integration."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from src.agents.idea_generator import (
    IDEA_GENERATOR_SYSTEM_PROMPT,
    IdeaGenerator,
    main,
    summarize_train_script,
)
from src.agents.planner import Planner
from src.core.schema import ResearchIdea, ResearchPlan
from src.llm.client import LLMClient


def sample_plan(**overrides):
    values = {
        "objective": "Cải thiện Fashion-MNIST trên CPU",
        "benchmark_name": "fashion_mnist",
        "baseline_metrics": {"test_accuracy": 0.688},
        "steps": ["Chạy baseline", "So sánh thí nghiệm với baseline"],
        "constraints": ["CPU; mỗi thí nghiệm tối đa 120 giây"],
        "max_iterations": 2,
    }
    values.update(overrides)
    return ResearchPlan(**values)


def sample_idea(index=1, **overrides):
    values = {
        "id": f"temporary_{index}",
        "title": f"Thử learning rate {index * 0.001}",
        "hypothesis": f"Learning rate {index * 0.001} giúp CNN hội tụ tốt hơn trong một epoch.",
        "rationale": "Điều chỉnh bước cập nhật có thể giảm dao động của loss.",
        "observable_prediction": "Dự đoán test_accuracy cao hơn baseline, giữ nguyên tập đánh giá.",
        "code_changes_plan": f"Đặt Adam lr={index * 0.001}, giữ nguyên seed, dữ liệu và số epoch.",
    }
    values.update(overrides)
    return values


class IdeaGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(spec=LLMClient)
        self.client.structured.return_value = {"ideas": [sample_idea(i) for i in range(1, 4)]}
        self.generator = IdeaGenerator(self.client)

    def test_passes_complete_plan_and_returns_initial_ideas(self):
        plan = sample_plan()
        original = plan.model_dump()
        ideas = self.generator.run(plan)
        self.assertEqual(len(ideas), 3)
        self.assertTrue(all(isinstance(idea, ResearchIdea) for idea in ideas))
        self.assertEqual(len({idea.id for idea in ideas}), 3)
        for idea in ideas:
            self.assertRegex(idea.id, r"^idea_[0-9a-f]{32}$")
            self.assertEqual(idea.iteration, 1)
            self.assertIsNone(idea.parent_idea_id)
        self.assertEqual(plan.model_dump(), original)
        args, kwargs = self.client.structured.call_args
        sent_payload = json.loads(args[1].split("\n\n", 1)[1])
        self.assertEqual(sent_payload["plan"], original)
        self.assertIn("baseline_context", sent_payload)
        self.assertEqual(
            sent_payload["baseline_context"]["baseline_metrics"], original["baseline_metrics"]
        )
        self.assertIn("exactly 3", args[1])
        self.assertEqual(kwargs["agent_name"], "idea_generator")
        self.assertEqual(kwargs["system_prompt"], IDEA_GENERATOR_SYSTEM_PROMPT)

    def test_custom_count_model_and_toy_diffusion(self):
        self.client.structured.return_value = {"ideas": [sample_idea()]}
        plan = sample_plan(
            objective="Giảm KL divergence cho Toy Diffusion 2D",
            benchmark_name="toy_diffusion", baseline_metrics={},
        )
        ideas = IdeaGenerator(self.client, model="test-model").run(plan, num_ideas=1)
        self.assertEqual(len(ideas), 1)
        args, kwargs = self.client.structured.call_args
        self.assertEqual(kwargs["model"], "test-model")
        self.assertIn('"benchmark_name": "toy_diffusion"', args[1])
        sent_payload = json.loads(args[1].split("\n\n", 1)[1])
        self.assertEqual(sent_payload["plan"]["baseline_metrics"], {})
        self.assertEqual(sent_payload["baseline_context"]["baseline_metrics"], {})
        self.assertEqual(sent_payload["baseline_context"]["primary_metric"], "kl_divergence")
        self.assertEqual(sent_payload["baseline_context"]["primary_goal"], "minimize")
        self.assertIn("NoiseMLP", sent_payload["baseline_context"]["train_script_summary"])

    def test_includes_f_mnist_baseline_metrics_and_train_script_context(self):
        plan = sample_plan(
            baseline_metrics={
                "train_loss": 1.6683,
                "test_loss": 0.9683,
                "test_accuracy": 0.688,
            },
            primary_metric="test_accuracy",
            primary_goal="maximize",
        )
        self.generator.run(plan)
        args, _ = self.client.structured.call_args
        sent_payload = json.loads(args[1].split("\n\n", 1)[1])
        ctx = sent_payload["baseline_context"]
        self.assertEqual(ctx["baseline_metrics"]["train_loss"], 1.6683)
        self.assertEqual(ctx["baseline_metrics"]["test_loss"], 0.9683)
        self.assertEqual(ctx["baseline_metrics"]["test_accuracy"], 0.688)
        self.assertEqual(ctx["primary_metric"], "test_accuracy")
        self.assertEqual(ctx["primary_goal"], "maximize")
        self.assertEqual(ctx["baseline_config"].get("epochs"), 1)
        self.assertIn("SmallCNN", ctx["train_script_summary"])
        self.assertIn("epochs=1", ctx["train_script_summary"])

    def test_explicit_baseline_overrides_do_not_mutate_plan(self):
        plan = sample_plan(baseline_metrics={})
        original = plan.model_dump()
        override_metrics = {"train_loss": 1.5, "test_loss": 1.0, "test_accuracy": 0.70}
        override_config = {"epochs": 1, "lr": 0.001, "batch_size": 64}
        override_summary = "Custom SmallCNN baseline trained for 1 epoch"

        self.generator.run(
            plan,
            baseline_metrics=override_metrics,
            baseline_config=override_config,
            baseline_summary=override_summary,
        )

        self.assertEqual(plan.model_dump(), original)
        args, _ = self.client.structured.call_args
        sent_payload = json.loads(args[1].split("\n\n", 1)[1])
        self.assertEqual(sent_payload["plan"]["baseline_metrics"], override_metrics)
        self.assertEqual(sent_payload["baseline_context"]["baseline_metrics"], override_metrics)
        self.assertEqual(sent_payload["baseline_context"]["baseline_config"], override_config)
        self.assertEqual(sent_payload["baseline_context"]["train_script_summary"], override_summary)

    def test_custom_source_path_and_invalid_baseline_args(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "train.py"
            script.write_text(
                '"""Custom CNN baseline."""\n'
                "import torch\n"
                "from torch import nn\n"
                "BASELINE_NAME = 'custom_cnn'\n"
                "class TinyNet(nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.fc = nn.Linear(10, 2)\n"
                "def train():\n"
                "    epochs = 2\n"
                "    lr = 0.005\n"
                "    optimizer = torch.optim.Adam([], lr=lr)\n",
                encoding="utf-8",
            )
            summary = summarize_train_script(script)
            self.assertIn("TinyNet", summary)
            self.assertIn("epochs=2", summary)
            self.assertIn("lr=0.005", summary)

            self.generator.run(sample_plan(), source_path=script)
            args, _ = self.client.structured.call_args
            sent_payload = json.loads(args[1].split("\n\n", 1)[1])
            self.assertIn("TinyNet", sent_payload["baseline_context"]["train_script_summary"])

        self.client.structured.reset_mock()
        with self.assertRaises(TypeError):
            self.generator.run(sample_plan(), baseline_metrics="invalid")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.generator.run(sample_plan(), baseline_metrics={"test_accuracy": True})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            self.generator.run(sample_plan(), baseline_config="invalid")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.generator.run(sample_plan(), baseline_summary=123)  # type: ignore[arg-type]
        self.client.structured.assert_not_called()

    def test_application_assigns_lineage_and_ids_without_mutating_provider_output(self):
        payload = {"ideas": [sample_idea(id="reused", iteration=9, parent_idea_id="fake_parent")]}
        self.client.structured.return_value = payload
        first = self.generator.run(sample_plan(), num_ideas=1)[0]
        second = self.generator.run(sample_plan(), num_ideas=1)[0]
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(first.iteration, 1)
        self.assertIsNone(first.parent_idea_id)
        self.assertEqual(payload["ideas"][0]["id"], "reused")
        self.assertEqual(payload["ideas"][0]["iteration"], 9)

    def test_invalid_inputs_do_not_call_provider(self):
        for value in [None, {}, "plan"]:
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.generator.run(value)
        for count, error in [(0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)]:
            with self.subTest(count=count), self.assertRaises(error):
                self.generator.run(sample_plan(), num_ideas=count)
        for overrides in [
            {"objective": " "}, {"steps": []}, {"steps": [" "]},
            {"benchmark_name": "unsupported"}, {"max_iterations": 0},
        ]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.generator.run(sample_plan(**overrides))
        self.client.structured.assert_not_called()

    def test_rejects_missing_or_empty_idea_fields(self):
        for name in ["title", "hypothesis", "rationale", "observable_prediction", "code_changes_plan"]:
            for value in [None, " \n"]:
                candidate = sample_idea()
                if value is None:
                    candidate.pop(name)
                else:
                    candidate[name] = value
                self.client.structured.return_value = {"ideas": [candidate]}
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.generator.run(sample_plan(), num_ideas=1)

    def test_rejects_malformed_batch_and_wrong_counts(self):
        for payload in [{}, {"ideas": []}, {"ideas": "invalid"}]:
            self.client.structured.return_value = payload
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                self.generator.run(sample_plan())
        for count in [1, 4]:
            self.client.structured.return_value = {"ideas": [sample_idea(i) for i in range(count)]}
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "exactly 3"):
                self.generator.run(sample_plan())

    def test_rejects_duplicate_hypotheses_ignoring_case_and_whitespace(self):
        self.client.structured.return_value = {"ideas": [
            sample_idea(1, hypothesis="  Lower learning rate improves accuracy. "),
            sample_idea(2, hypothesis="LOWER   learning rate improves accuracy."),
        ]}
        with self.assertRaisesRegex(ValueError, "duplicate hypotheses"):
            self.generator.run(sample_plan(), num_ideas=2)

    def test_provider_failure_propagates_without_retry_or_fake_ideas(self):
        self.client.structured.side_effect = RuntimeError("Provider unavailable")
        with self.assertRaisesRegex(RuntimeError, "Provider unavailable"):
            self.generator.run(sample_plan())
        self.client.structured.assert_called_once()

    def test_planner_to_generator_uses_shared_structured_client(self):
        client = LLMClient()
        chat_model = Mock()
        chat_model.with_structured_output.return_value.invoke.side_effect = [
            sample_plan().model_dump(),
            {"ideas": [sample_idea(i) for i in range(1, 4)]},
        ]
        with patch.object(client, "get_model", return_value=chat_model) as get_model:
            plan = Planner(client).run("Cải thiện Fashion-MNIST trên CPU")
            ideas = IdeaGenerator(client).run(plan)
        self.assertEqual(len(ideas), 3)
        self.assertEqual(client.call_count, 2)
        second_messages = chat_model.with_structured_output.return_value.invoke.call_args.args[0]
        self.assertIsInstance(second_messages[0], SystemMessage)
        self.assertIsInstance(second_messages[1], HumanMessage)
        self.assertEqual(second_messages[0].content, IDEA_GENERATOR_SYSTEM_PROMPT)
        self.assertIn(plan.objective, second_messages[1].content)
        self.assertEqual(
            [call.kwargs["agent_name"] for call in get_model.call_args_list],
            ["planner", "idea_generator"],
        )

    def test_cli_reads_utf8_bom_plan_and_prints_idea_list(self):
        plan = sample_plan()
        idea = ResearchIdea(**sample_idea())
        with tempfile.TemporaryDirectory() as directory:
            plan_file = Path(directory) / "plan.json"
            plan_file.write_text(plan.model_dump_json(), encoding="utf-8-sig")
            with patch("sys.argv", ["idea_generator", str(plan_file), "--num-ideas", "1", "--model", "test-model"]), \
                 patch("src.agents.idea_generator.IdeaGenerator") as generator_cls, \
                 patch("builtins.print") as output:
                generator_cls.return_value.run.return_value = [idea]
                self.assertEqual(main(), 0)
        generator_cls.assert_called_once_with(model="test-model")
        generator_cls.return_value.run.assert_called_once_with(plan, num_ideas=1)
        self.assertEqual(json.loads(output.call_args.args[0]), [idea.model_dump(mode="json")])


if __name__ == "__main__":
    unittest.main()
