"""Interface for isolated experiment execution.

No isolation or process execution is implemented by this skeleton.
"""

from pathlib import Path

from src.core.schema import ExperimentResult


class SandboxRunner:
    def run(
        self, idea_id: str, script: Path, work_dir: Path, timeout_seconds: int
    ) -> ExperimentResult:
        raise NotImplementedError("Sandbox execution is not implemented yet.")
