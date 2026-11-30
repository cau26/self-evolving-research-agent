"""Run one experiment script in a subprocess and read its metrics.json.

The child is killed if it exceeds the timeout. Runtime failures stay inside
ExperimentResult so the caller can hand the log back to the model.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal, Optional

from src.core.schema import ExperimentResult

DEFAULT_TIMEOUT_SECONDS = 120
_LOG_LIMIT = 8000
_ERROR_LIMIT = 4000
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_FMNIST_DATA_DIR = _PROJECT_ROOT / "benchmarks" / "f_mnist" / "data"
_PrimaryGoal = Literal["minimize", "maximize"]


class SandboxRunner:
    """Execute a Python script with a hard timeout and collect real metrics."""

    def run(
        self,
        idea_id: str,
        script: Path,
        work_dir: Path,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> ExperimentResult:
        # Resolve before launch. A relative script plus cwd=work_dir makes
        # Python look up the script inside the work directory and doubles the path.
        work_dir = Path(work_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        script = Path(script).resolve()
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        if not script.is_file():
            return self._result(
                idea_id,
                success=False,
                logs="",
                elapsed=0.0,
                error=f"Script not found: {script}",
            )

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        # Copied scripts must reuse the shared Fashion-MNIST cache. A data
        # folder next to the copy would download the dataset on every iteration.
        if not env.get("FMNIST_DATA_DIR", "").strip():
            env["FMNIST_DATA_DIR"] = str(_FMNIST_DATA_DIR)
        previous = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            str(_PROJECT_ROOT)
            if not previous
            else str(_PROJECT_ROOT) + os.pathsep + previous
        )

        started_wall = time.time()
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.perf_counter() - started
            logs = _join_logs(_as_text(exc.stdout), _as_text(exc.stderr))
            return self._result(
                idea_id,
                success=False,
                logs=_clip(logs, _LOG_LIMIT),
                elapsed=elapsed,
                error=(
                    f"TimeoutExpired after {timeout_seconds}s\n"
                    + _clip(logs, _ERROR_LIMIT)
                ).strip(),
            )
        except OSError as exc:
            elapsed = time.perf_counter() - started
            return self._result(
                idea_id,
                success=False,
                logs="",
                elapsed=elapsed,
                error=f"OSError: {exc}",
            )

        elapsed = time.perf_counter() - started
        logs = _join_logs(completed.stdout or "", completed.stderr or "")
        logs = f"exit_code={completed.returncode}\n{logs}"
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            return self._result(
                idea_id,
                success=False,
                logs=_clip(logs, _LOG_LIMIT),
                elapsed=elapsed,
                error=_clip(detail or f"Process exited with code {completed.returncode}", _ERROR_LIMIT),
            )

        metrics_path = _fresh_metrics(work_dir, script, started_wall)
        if metrics_path is None:
            return self._result(
                idea_id,
                success=False,
                logs=_clip(logs, _LOG_LIMIT),
                elapsed=elapsed,
                error="Run exited 0 but did not write a new metrics.json",
            )

        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return self._result(
                idea_id,
                success=False,
                logs=_clip(logs, _LOG_LIMIT),
                elapsed=elapsed,
                error=f"metrics.json is not valid JSON: {exc}",
            )

        primary_metric, primary_goal, primary_value = _primary_objective(payload)
        objective = {
            "primary_metric": primary_metric,
            "primary_goal": primary_goal,
            "primary_value": primary_value,
        }

        if isinstance(payload, dict) and payload.get("success") is False:
            return self._result(
                idea_id,
                success=False,
                logs=_clip(logs, _LOG_LIMIT),
                elapsed=elapsed,
                error="metrics.json reported success=false",
                artifacts=_artifacts(metrics_path),
                **objective,
            )

        metrics = _numeric_metrics(payload)
        if not metrics:
            return self._result(
                idea_id,
                success=False,
                logs=_clip(logs, _LOG_LIMIT),
                elapsed=elapsed,
                error="metrics.json contained no numeric metrics",
                artifacts=_artifacts(metrics_path),
                **objective,
            )

        return self._result(
            idea_id,
            success=True,
            logs=_clip(logs, _LOG_LIMIT),
            elapsed=elapsed,
            error=None,
            metrics=metrics,
            artifacts=_artifacts(metrics_path),
            **objective,
        )

    @staticmethod
    def _result(
        idea_id: str,
        *,
        success: bool,
        logs: str,
        elapsed: float,
        error: Optional[str],
        metrics: Optional[dict[str, float]] = None,
        artifacts: Optional[list[str]] = None,
        primary_metric: Optional[str] = None,
        primary_goal: Optional[_PrimaryGoal] = None,
        primary_value: Optional[float] = None,
    ) -> ExperimentResult:
        return ExperimentResult(
            idea_id=idea_id,
            success=success,
            metrics=metrics or {},
            primary_metric=primary_metric,
            primary_goal=primary_goal,
            primary_value=primary_value,
            artifacts=artifacts or [],
            logs=logs,
            execution_time_seconds=round(elapsed, 4),
            diff_patch="",
            error_traceback=error,
        )


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _join_logs(stdout: str, stderr: str) -> str:
    parts = []
    if stdout.strip():
        parts.append(stdout.rstrip())
    if stderr.strip():
        parts.append(stderr.rstrip())
    return "\n".join(parts)


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return "[truncated]\n" + text[-limit:]


def _fresh_metrics(work_dir: Path, script: Path, started_wall: float) -> Optional[Path]:
    candidates = [
        work_dir / "metrics.json",
        work_dir / "baseline_out" / "metrics.json",
        script.parent / "metrics.json",
        script.parent / "baseline_out" / "metrics.json",
    ]
    seen: set[Path] = set()
    ordered: list[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            ordered.append(path)
    for path in sorted(work_dir.rglob("metrics.json")):
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            ordered.append(path)

    fresh = [
        path
        for path in ordered
        if path.is_file() and path.stat().st_mtime >= started_wall - 1.0
    ]
    if not fresh:
        return None
    return max(fresh, key=lambda path: path.stat().st_mtime)


def _primary_objective(
    payload: Any,
) -> tuple[Optional[str], Optional[_PrimaryGoal], Optional[float]]:
    """Keep the benchmark target that sits beside the numeric metrics object."""
    if not isinstance(payload, dict):
        return None, None, None

    raw_metric = payload.get("primary_metric")
    metric = raw_metric.strip() if isinstance(raw_metric, str) else ""
    metric_name = metric or None

    raw_goal = payload.get("primary_goal")
    goal: Optional[_PrimaryGoal] = raw_goal if raw_goal in {"minimize", "maximize"} else None

    raw_value = payload.get("primary_value")
    value: Optional[float] = None
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        value = float(raw_value)
    elif metric_name:
        source = payload.get("metrics")
        if isinstance(source, dict):
            nested = source.get(metric_name)
            if isinstance(nested, (int, float)) and not isinstance(nested, bool):
                value = float(nested)
    return metric_name, goal, value


def _numeric_metrics(payload: Any) -> dict[str, float]:
    if not isinstance(payload, dict):
        return {}
    source = payload.get("metrics")
    if not isinstance(source, dict):
        source = payload
    metrics: dict[str, float] = {}
    for key, value in source.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        metrics[str(key)] = float(value)
    return metrics


def _artifacts(metrics_path: Path) -> list[str]:
    folder = metrics_path.parent
    names = [metrics_path]
    for pattern in ("*.png", "*.svg", "*.pdf"):
        names.extend(sorted(folder.glob(pattern)))
    unique: list[str] = []
    seen: set[str] = set()
    for path in names:
        text = str(path.resolve())
        if text not in seen and path.is_file():
            seen.add(text)
            unique.append(text)
    return unique
