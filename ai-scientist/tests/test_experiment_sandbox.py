"""Independent checks for the sandbox and experiment debug loop.

Uses a mock idea JSON and a scripted completer. No LLM API key is required.
"""

from __future__ import annotations

import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.experiment_agent import MAX_REPAIRS, ExperimentAgent
from src.core.schema import ResearchIdea
from src.execution.sandbox_runner import SandboxRunner

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mock_idea.json"
ORIGINAL = textwrap.dedent(
    """\
    import json
    from pathlib import Path

    TARGET = 0.10


    def main() -> None:
        payload = {"success": True, "metrics": {"test_accuracy": TARGET}}
        Path("metrics.json").write_text(json.dumps(payload), encoding="utf-8")
        print("baseline", TARGET)


    if __name__ == "__main__":
        main()
    """
)
BROKEN = textwrap.dedent(
    """\
    def main() -> None:
        raise RuntimeError("boom-mock")


    if __name__ == "__main__":
        main()
    """
)
FIXED = textwrap.dedent(
    """\
    import json
    from pathlib import Path

    TARGET = 0.80


    def main() -> None:
        payload = {"success": True, "metrics": {"test_accuracy": TARGET}}
        Path("metrics.json").write_text(json.dumps(payload), encoding="utf-8")
        print("fixed", TARGET)


    if __name__ == "__main__":
        main()
    """
)


class ScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.prompts: list[str] = []

    def complete(self, prompt: str, **kwargs: object) -> str:
        self.prompts.append(prompt)
        index = min(len(self.prompts) - 1, len(self._responses) - 1)
        return self._responses[index]


def _idea() -> ResearchIdea:
    return ResearchIdea.model_validate_json(FIXTURE.read_text(encoding="utf-8"))


class SandboxTests(unittest.TestCase):
    def test_success_reads_nested_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            script = work / "train.py"
            script.write_text(
                textwrap.dedent(
                    """\
                    import json
                    from pathlib import Path

                    out = Path("baseline_out")
                    out.mkdir()
                    (out / "loss_curve.png").write_bytes(b"png")
                    payload = {
                        "success": True,
                        "metrics": {"test_accuracy": 0.5, "train_loss": 1.25},
                        "elapsed_seconds": 9,
                    }
                    (out / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
                    print("ran-ok")
                    """
                ),
                encoding="utf-8",
            )
            result = SandboxRunner().run("idea_ok", script, work, timeout_seconds=30)

        self.assertTrue(result.success)
        self.assertEqual(result.metrics["test_accuracy"], 0.5)
        self.assertEqual(result.metrics["train_loss"], 1.25)
        self.assertNotIn("elapsed_seconds", result.metrics)
        self.assertTrue(any(path.endswith("loss_curve.png") for path in result.artifacts))
        self.assertIn("ran-ok", result.logs)
        self.assertIsNone(result.error_traceback)

    def test_runtime_error_is_captured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "metrics.json").write_text(
                json.dumps({"metrics": {"test_accuracy": 0.99}}),
                encoding="utf-8",
            )
            script = work / "train.py"
            script.write_text(
                "print('before')\nraise RuntimeError('boom-mock')\n",
                encoding="utf-8",
            )
            result = SandboxRunner().run("idea_bad", script, work, timeout_seconds=30)

        self.assertFalse(result.success)
        self.assertEqual(result.metrics, {})
        self.assertIn("boom-mock", result.error_traceback or "")
        self.assertIn("before", result.logs)

    def test_timeout_does_not_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            script = work / "train.py"
            script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
            result = SandboxRunner().run("idea_slow", script, work, timeout_seconds=1)

        self.assertFalse(result.success)
        self.assertIn("TimeoutExpired", result.error_traceback or "")
        self.assertLess(result.execution_time_seconds, 15)


class ExperimentAgentTests(unittest.TestCase):
    def test_repairs_once_using_mock_idea(self) -> None:
        llm = ScriptedLLM([BROKEN, FIXED])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "baseline.py"
            source.write_text(ORIGINAL, encoding="utf-8")
            result = ExperimentAgent(llm=llm, timeout_seconds=30).run(
                _idea(),
                source,
                work_dir=root / "run",
            )

        self.assertTrue(result.success)
        self.assertEqual(result.idea_id, "idea_mock_001")
        self.assertEqual(result.metrics["test_accuracy"], 0.80)
        self.assertEqual(len(llm.prompts), 2)
        self.assertIn("boom-mock", llm.prompts[1])
        self.assertIn("Đổi TARGET từ 0.10 lên 0.80", llm.prompts[0])
        self.assertIn("TARGET = 0.80", result.diff_patch)
        self.assertIn("attempt=2/4", result.logs)

    def test_stops_after_three_repairs(self) -> None:
        llm = ScriptedLLM([BROKEN])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "baseline.py"
            source.write_text(ORIGINAL, encoding="utf-8")
            result = ExperimentAgent(llm=llm, timeout_seconds=30).run(
                _idea(),
                source,
                work_dir=root / "run",
            )

        self.assertFalse(result.success)
        self.assertEqual(len(llm.prompts), 1 + MAX_REPAIRS)
        self.assertIn("boom-mock", result.error_traceback or "")
        self.assertIn("attempt=4/4", result.logs)


if __name__ == "__main__":
    unittest.main()
