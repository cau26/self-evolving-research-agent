"""Shared metrics.json contract for phase-1 baselines.

Both Toy Diffusion 2D and reduced Fashion-MNIST must emit the same file
shape so later sandbox and review code can read either benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_run_output(
    output_dir: Path,
    *,
    benchmark: str,
    baseline_name: str,
    seed: int,
    primary_metric: str,
    primary_goal: str,
    metrics: dict[str, float],
    elapsed_seconds: float,
    config: dict[str, Any],
    artifacts: list[str],
) -> Path:
    """Write metrics.json after the chart files already exist on disk.

    ``primary_goal`` is ``minimize`` or ``maximize``. Numeric metrics are
    coerced to float so the file matches ``ExperimentResult.metrics``.
    """
    if primary_goal not in {"minimize", "maximize"}:
        raise ValueError("primary_goal must be 'minimize' or 'maximize'")
    if primary_metric not in metrics:
        raise ValueError(f"primary_metric {primary_metric!r} is not in metrics")

    output_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in artifacts if not (output_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing chart files in {output_dir}: {missing}")

    numeric = {key: float(value) for key, value in metrics.items()}
    payload: dict[str, Any] = {
        "benchmark": benchmark,
        "baseline_name": baseline_name,
        "seed": int(seed),
        "success": True,
        "primary_metric": primary_metric,
        "primary_goal": primary_goal,
        "primary_value": numeric[primary_metric],
        "metrics": numeric,
        "elapsed_seconds": round(float(elapsed_seconds), 4),
        "config": config,
        "artifacts": list(artifacts),
    }
    path = output_dir / "metrics.json"
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path
