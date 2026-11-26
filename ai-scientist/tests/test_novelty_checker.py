"""Offline novelty checks, retrieval deadlines, and three-agent integration."""

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from src.agents.idea_generator import IdeaGenerator
from src.agents.novelty_checker import NoveltyChecker, main
from src.agents.planner import Planner
from src.core.schema import NoveltyAssessment, ResearchIdea, ResearchPlan
from src.execution.arxiv_search import ArxivSearch, main as search_main
from src.llm.client import LLMClient


QUERY = "Fashion MNIST learning rate convolutional network"
DECISION = {"is_novel": True, "rationale": "Ý tưởng khác các cơ chế mô tả trong abstract; cần kiểm tra thêm."}


def idea(**overrides):
    data = {
        "id": "idea_001", "title": "Điều chỉnh learning rate",
        "hypothesis": "Giảm learning rate giúp CNN hội tụ ổn định hơn trong một epoch.",
        "rationale": "Bước cập nhật nhỏ hơn có thể giảm dao động loss.",
        "observable_prediction": "Dự đoán test_accuracy cao hơn baseline với cùng seed.",
        "code_changes_plan": "Giảm lr của Adam; giữ nguyên dữ liệu, số epoch và seed.",
    }
    data.update(overrides)
    return ResearchIdea(**data)


def paper(index=1, **overrides):
    data = {
        "page_content": f"Study {index} compares learning rates for small classifiers.",
        "metadata": {"Entry ID": f"https://arxiv.org/abs/2401.{index:05d}", "Title": f"Study {index}"},
    }
    data.update(overrides)
    return Document(**data)


class NoveltyCheckerTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(spec=LLMClient)
        self.client.structured.side_effect = [{"query": QUERY}, DECISION]
        self.search = Mock()
        self.search.get_summaries_as_docs.return_value = [paper()]
        self.checker = NoveltyChecker(self.client, arxiv_wrapper=self.search)

    def test_query_evidence_and_provenance_are_preserved(self):
        candidate = idea()
        original = candidate.model_dump()
        result = self.checker.run(candidate)
        self.assertIsInstance(result, NoveltyAssessment)
        self.assertTrue(result.is_novel)
        self.assertEqual(result.idea_id, candidate.id)
        self.assertEqual(result.queries_used, [QUERY])
        self.assertEqual(result.matched_papers, [paper().metadata["Entry ID"]])
        self.assertEqual(candidate.model_dump(), original)
        self.search.get_summaries_as_docs.assert_called_once_with(QUERY)
        self.assertEqual(self.client.structured.call_count, 2)
        evidence = json.loads(self.client.structured.call_args.args[1])
        self.assertEqual(evidence["idea"], original)
        self.assertEqual(evidence["papers"][0]["abstract"], paper().page_content)
        self.assertEqual(self.client.structured.call_args.kwargs["agent_name"], "novelty_checker")

    def test_exact_historical_duplicate_skips_both_services(self):
        candidate = idea(hypothesis="  LOWER learning rate improves accuracy. ")
        previous = idea(id="old_idea", hypothesis="lower   learning rate improves accuracy.")
        result = self.checker.run(candidate, [previous])
        self.assertFalse(result.is_novel)
        self.assertIn("old_idea", result.rationale)
        self.assertEqual(result.matched_papers, [])
        self.assertEqual(result.queries_used, [])
        self.client.structured.assert_not_called()
        self.search.get_summaries_as_docs.assert_not_called()

    def test_explicit_query_model_and_semantic_history_rejection(self):
        self.client.structured.side_effect = None
        self.client.structured.return_value = {"is_novel": False, "rationale": "Lặp lại cơ chế của ý tưởng trước."}
        previous = idea(id="old", hypothesis="Use smaller Adam updates to reduce oscillation.")
        checker = NoveltyChecker(self.client, arxiv_wrapper=self.search, model="test-model")
        result = checker.run(idea(), [previous], query=f"  {QUERY}  ")
        self.assertFalse(result.is_novel)
        self.client.structured.assert_called_once()
        self.assertEqual(self.client.structured.call_args.kwargs["model"], "test-model")
        evidence = json.loads(self.client.structured.call_args.args[1])
        self.assertEqual(evidence["history"][0]["id"], "old")
        self.search.get_summaries_as_docs.assert_called_once_with(QUERY)

    def test_empty_search_does_not_mean_novel(self):
        self.search.get_summaries_as_docs.return_value = []
        result = self.checker.run(idea())
        self.assertFalse(result.is_novel)
        self.assertIn("insufficient evidence", result.rationale)
        self.assertEqual(result.queries_used, [QUERY])
        self.assertEqual(result.matched_papers, [])
        self.assertEqual(self.client.structured.call_count, 1)

    def test_at_most_three_unique_abstracts_with_bounded_content(self):
        self.search.get_summaries_as_docs.return_value = [
            paper(1, page_content="A" * 5000), paper(1), paper(2), paper(3),
        ]
        result = self.checker.run(idea())
        evidence = json.loads(self.client.structured.call_args.args[1])
        self.assertEqual(len(evidence["papers"]), 2)
        self.assertEqual(len(evidence["papers"][0]["abstract"]), 2000)
        self.assertEqual(len(result.matched_papers), 2)

    def test_llm_cannot_replace_idea_id_or_inject_citations(self):
        forged = dict(DECISION, idea_id="wrong", matched_papers=["https://fake.example/paper"])
        self.client.structured.side_effect = [{"query": QUERY}, forged]
        result = self.checker.run(idea())
        self.assertEqual(result.idea_id, "idea_001")
        self.assertEqual(result.matched_papers, [paper().metadata["Entry ID"]])

    def test_invalid_input_does_not_call_services(self):
        for candidate in [None, {}, "idea"]:
            with self.subTest(candidate=candidate), self.assertRaises(TypeError):
                self.checker.run(candidate)
        for field in ["id", "title", "hypothesis"]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.checker.run(idea(**{field: " "}))
        for history in ["history", [{}]]:
            with self.subTest(history=history), self.assertRaises(TypeError):
                self.checker.run(idea(), history)
        for query in [" ", "x" * 301, 123]:
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.checker.run(idea(), query=query)
        self.client.structured.assert_not_called()
        self.search.get_summaries_as_docs.assert_not_called()

    def test_invalid_generated_query_is_not_searched(self):
        for result in [{}, {"query": " "}, {"query": "x" * 301}]:
            self.client.structured.side_effect = None
            self.client.structured.return_value = result
            with self.subTest(result=result), self.assertRaises(ValueError):
                self.checker.run(idea())
        self.search.get_summaries_as_docs.assert_not_called()

    def test_search_failure_or_timeout_does_not_produce_a_verdict(self):
        for error in [RuntimeError("API error"), TimeoutError("deadline")]:
            self.client.structured.reset_mock()
            self.client.structured.side_effect = [{"query": QUERY}, DECISION]
            self.search.get_summaries_as_docs.side_effect = error
            with self.subTest(error=error), self.assertRaises(type(error)):
                self.checker.run(idea())
            self.assertEqual(self.client.structured.call_count, 1)

    def test_wrapper_error_document_aborts_assessment(self):
        self.search.get_summaries_as_docs.return_value = [Document(page_content="Arxiv exception: HTTP 503")]
        with self.assertRaisesRegex(RuntimeError, "malformed paper"):
            self.checker.run(idea())
        self.assertEqual(self.client.structured.call_count, 1)

    def test_invalid_decision_and_provider_errors_propagate(self):
        for decision in [{}, {"is_novel": True, "rationale": " "}]:
            self.client.structured.side_effect = [{"query": QUERY}, decision]
            with self.subTest(decision=decision), self.assertRaises(ValueError):
                self.checker.run(idea())
        self.client.structured.side_effect = RuntimeError("Provider unavailable")
        with self.assertRaisesRegex(RuntimeError, "Provider unavailable"):
            self.checker.run(idea())

    def test_planner_generator_novelty_pipeline_with_shared_client(self):
        client = LLMClient()
        chat_model = Mock()
        plan = ResearchPlan(objective="Cải thiện Fashion-MNIST trên CPU", steps=["Chạy baseline"])
        chat_model.with_structured_output.return_value.invoke.side_effect = [
            plan.model_dump(), {"ideas": [idea().model_dump()]}, {"query": QUERY}, DECISION,
        ]
        with patch.object(client, "get_model", return_value=chat_model) as get_model:
            plan = Planner(client).run(plan.objective)
            candidate = IdeaGenerator(client).run(plan, num_ideas=1)[0]
            result = NoveltyChecker(client, arxiv_wrapper=self.search).run(candidate, [])
        self.assertEqual(result.idea_id, candidate.id)
        self.assertEqual(client.call_count, 4)
        self.assertEqual(
            [call.kwargs["agent_name"] for call in get_model.call_args_list],
            ["planner", "idea_generator", "novelty_checker", "novelty_checker"],
        )

    def test_cli_reads_one_idea_and_history_and_prints_assessment(self):
        candidate, previous = idea(), idea(id="old", hypothesis="Different hypothesis")
        assessment = NoveltyAssessment(idea_id=candidate.id, **DECISION)
        with tempfile.TemporaryDirectory() as directory:
            idea_file, history_file = Path(directory) / "idea.json", Path(directory) / "history.json"
            idea_file.write_text(candidate.model_dump_json(), encoding="utf-8-sig")
            history_file.write_text(json.dumps([previous.model_dump()]), encoding="utf-8")
            argv = ["novelty_checker", str(idea_file), "--history", str(history_file), "--query", QUERY]
            with patch("sys.argv", argv), patch("src.agents.novelty_checker.NoveltyChecker") as checker, \
                 patch("builtins.print") as output:
                checker.return_value.run.return_value = assessment
                self.assertEqual(main(), 0)
        checker.return_value.run.assert_called_once_with(candidate, [previous], query=QUERY)
        self.assertEqual(NoveltyAssessment.model_validate_json(output.call_args.args[0]), assessment)


class ArxivSearchTests(unittest.TestCase):
    def test_adapter_has_real_deadline_and_caps_output(self):
        payload = [{"page_content": p.page_content, "metadata": p.metadata} for p in [paper(i) for i in range(4)]]
        with patch("src.execution.arxiv_search.subprocess.run", return_value=SimpleNamespace(stdout=json.dumps(payload))) as run:
            documents = ArxivSearch(timeout_seconds=5).get_summaries_as_docs(QUERY)
        self.assertEqual(len(documents), 3)
        self.assertEqual(run.call_args.kwargs["timeout"], 5)
        self.assertTrue(run.call_args.kwargs["check"])
        self.assertIn("-B", run.call_args.args[0])
        self.assertEqual(run.call_args.args[0][-4:], ["--top-k", "3", "--", QUERY])

    def test_timeout_and_worker_failure_raise(self):
        cases = [
            (subprocess.TimeoutExpired("worker", 5), TimeoutError),
            (subprocess.CalledProcessError(1, "worker"), RuntimeError),
        ]
        for error, expected in cases:
            with self.subTest(error=error), \
                 patch("src.execution.arxiv_search.subprocess.run", side_effect=error), \
                 self.assertRaises(expected):
                ArxivSearch(timeout_seconds=5).get_summaries_as_docs(QUERY)

    def test_rejects_invalid_limits(self):
        for top_k in [0, 4, True, 1.5]:
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                NoveltyChecker(top_k=top_k)
        for timeout in [0, -1, float("nan"), float("inf"), True, "30"]:
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                ArxivSearch(timeout_seconds=timeout)

    def test_worker_configures_wrapper_for_three_abstracts_not_pdfs(self):
        with patch("langchain_community.utilities.arxiv.ArxivAPIWrapper") as wrapper, \
             patch("sys.argv", ["arxiv_search", QUERY]), patch("builtins.print") as output:
            wrapper.return_value.get_summaries_as_docs.return_value = [paper(i, page_content="A" * 4000) for i in range(4)]
            self.assertEqual(search_main(), 0)
        wrapper.assert_called_once_with(top_k_results=3, load_max_docs=3, doc_content_chars_max=2000)
        wrapper.return_value.get_summaries_as_docs.assert_called_once_with(QUERY)
        wrapper.return_value.load.assert_not_called()
        payload = json.loads(output.call_args.args[0])
        self.assertEqual(len(payload), 3)
        self.assertEqual(len(payload[0]["page_content"]), 2000)

    def test_real_wrapper_normalizes_mock_arxiv_result(self):
        from langchain_community.utilities.arxiv import ArxivAPIWrapper

        result = SimpleNamespace(
            summary="A real wrapper processes this mocked abstract.",
            entry_id="https://arxiv.org/abs/2401.00001",
            updated=datetime(2024, 1, 1, tzinfo=timezone.utc), title="Study 1",
            authors=[SimpleNamespace(name="Example Author")],
        )
        with patch.object(ArxivAPIWrapper, "_fetch_results", return_value=iter([result])), \
             patch("sys.argv", ["arxiv_search", QUERY]), patch("builtins.print") as output:
            self.assertEqual(search_main(), 0)
        doc = Document(**json.loads(output.call_args.args[0])[0])
        self.assertEqual(doc.metadata["Entry ID"], result.entry_id)
        self.assertEqual(doc.metadata["Published"], "2024-01-01")
        self.assertEqual(doc.page_content, result.summary)


if __name__ == "__main__":
    unittest.main()
