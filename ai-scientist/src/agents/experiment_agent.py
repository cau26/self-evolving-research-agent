"""Edit a baseline script from a research idea and run it in the sandbox.

The first draft comes from the LangChain client. If the script fails, the
stderr/stdout log is sent back to the model. Repairs stop after 3 attempts.
Logs from failed attempts stay on the final ExperimentResult.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Optional, Protocol

from src.core.schema import ExperimentResult, ResearchIdea
from src.execution.sandbox_runner import DEFAULT_TIMEOUT_SECONDS, SandboxRunner

MAX_REPAIRS = 3
_ATTEMPT_NOTE_LIMIT = 2000
_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_SYSTEM_PROMPT = """Bạn là Experiment Agent. Hãy sửa đúng một file Python để kiểm chứng giả thuyết.
Quy tắc:
- Chỉ trả về một khối ```python ... ``` chứa toàn bộ file, không thêm lời giải thích.
- Giữ script chạy được bằng `python <file>` trên CPU và kết thúc dưới 120 giây.
- Không bịa số đo. Script phải tự chạy và ghi metrics.json.
- metrics.json phải có object "metrics" chứa các số float và "success": true khi chạy xong.
- Giữ primary_metric, primary_goal và primary_value nếu file gốc đã ghi các trường này.
- Giữ cách chọn thư mục dữ liệu qua FMNIST_DATA_DIR hoặc resolve_data_dir. Không trỏ DATA_DIR vào thư mục của file đang chạy.
- Không xóa bước ghi metrics.json và ảnh biểu đồ nếu file gốc đã có.
"""


class LLMCompleter(Protocol):
    def complete(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        agent_name: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
    ) -> str:
        """Return the model text for one prompt."""


class ExperimentAgent:
    """Generate a code edit, execute it, and debug at most three times."""

    def __init__(
        self,
        llm: Optional[LLMCompleter] = None,
        sandbox: Optional[SandboxRunner] = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if llm is None:
            from src.llm.client import LLMClient

            llm = LLMClient()
        self.llm = llm
        self.sandbox = sandbox or SandboxRunner()
        self.timeout_seconds = timeout_seconds

    def run(
        self,
        idea: ResearchIdea,
        source_path: Path,
        work_dir: Optional[Path] = None,
    ) -> ExperimentResult:
        """Apply ``idea`` to the baseline at ``source_path`` and return evidence."""
        source_path = Path(source_path)
        original = source_path.read_text(encoding="utf-8")
        if work_dir is None:
            work_dir = (
                Path(__file__).resolve().parents[2]
                / "runs"
                / "experiments"
                / _safe_id(idea.id)
            )
        work_dir.mkdir(parents=True, exist_ok=True)
        script_path = work_dir / source_path.name

        code = self._complete(
            self._initial_prompt(idea, source_path.name, original)
        )
        total_attempts = 1 + MAX_REPAIRS
        last_result: Optional[ExperimentResult] = None
        failed_notes: list[str] = []

        for attempt in range(1, total_attempts + 1):
            script_path.write_text(code, encoding="utf-8")
            result = self.sandbox.run(
                idea.id,
                script_path,
                work_dir,
                self.timeout_seconds,
            )
            sandbox_logs = result.logs
            result.diff_patch = _unified_diff(original, code, source_path.name)
            current_logs = f"attempt={attempt}/{total_attempts}\n{sandbox_logs}"
            if failed_notes:
                result.logs = "\n".join(failed_notes) + "\n" + current_logs
            else:
                result.logs = current_logs
            last_result = result
            if result.success or attempt == total_attempts:
                return result
            failed_notes.append(
                _failure_note(
                    attempt,
                    total_attempts,
                    result.error_traceback,
                    sandbox_logs,
                )
            )
            code = self._complete(
                self._repair_prompt(idea, source_path.name, code, result)
            )

        assert last_result is not None
        return last_result

    def _complete(self, prompt: str) -> str:
        text = self.llm.complete(
            prompt,
            agent_name="experiment_agent",
            system_prompt=_SYSTEM_PROMPT,
            temperature=0.2,
        )
        try:
            return _extract_python(text)
        except ValueError:
            return text if text.strip() else "raise RuntimeError('empty model response')\n"

    @staticmethod
    def _initial_prompt(idea: ResearchIdea, filename: str, original: str) -> str:
        return (
            f"File gốc: {filename}\n"
            f"Ý tưởng: {idea.title}\n"
            f"Giả thuyết: {idea.hypothesis}\n"
            f"Dự đoán quan sát được: {idea.observable_prediction}\n"
            f"Kế hoạch sửa code: {idea.code_changes_plan}\n\n"
            "Hãy viết lại toàn bộ file để kiểm chứng giả thuyết này.\n\n"
            f"```python\n{original.rstrip()}\n```"
        )

    @staticmethod
    def _repair_prompt(
        idea: ResearchIdea,
        filename: str,
        previous_code: str,
        result: ExperimentResult,
    ) -> str:
        error = result.error_traceback or result.logs or "unknown failure"
        return (
            f"File {filename} chạy lỗi. Đây là lần sửa lỗi, không được đổi giả thuyết.\n"
            f"Giả thuyết giữ nguyên: {idea.hypothesis}\n"
            f"Kế hoạch sửa code: {idea.code_changes_plan}\n\n"
            f"Log lỗi:\n{error}\n\n"
            "Hãy trả lại toàn bộ file đã sửa.\n\n"
            f"```python\n{previous_code.rstrip()}\n```"
        )


def _failure_note(
    attempt: int,
    total: int,
    error: Optional[str],
    sandbox_logs: str,
) -> str:
    """Keep a short record of one failed draft so later attempts do not erase it."""
    detail = (error or sandbox_logs or "unknown failure").strip()
    if len(detail) > _ATTEMPT_NOTE_LIMIT:
        detail = "[truncated]\n" + detail[-_ATTEMPT_NOTE_LIMIT:]
    return f"--- attempt {attempt}/{total} failed ---\n{detail}"


def _extract_python(text: str) -> str:
    matches = [block.strip() for block in _FENCE.findall(text) if block.strip()]
    if matches:
        return matches[-1] + "\n"
    stripped = text.strip()
    if stripped.startswith(("import ", "from ", "#!", '"""', "'''", "#", "raise ")):
        return stripped + "\n"
    raise ValueError("LLM response did not contain Python source")


def _unified_diff(original: str, updated: str, filename: str) -> str:
    diff = difflib.unified_diff(
        original.splitlines(keepends=True),
        updated.splitlines(keepends=True),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
    )
    return "".join(diff)


def _safe_id(idea_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", idea_id).strip("._")
    return cleaned or "idea"
