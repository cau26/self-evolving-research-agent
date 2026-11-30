"""CLI entry point. Run from the project root: python -m src.main."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import yaml

from src.agents.experiment_agent import ExperimentAgent
from src.agents.idea_generator import IdeaGenerator
from src.agents.novelty_checker import NoveltyChecker
from src.agents.planner import Planner
from src.agents.review_agent import ReviewAgent
from src.core.budget import Budget
from src.core.iteration_manager import IterationManager, compute_metric_delta
from src.core.schema import IterationRecord, LoopMode
from src.core.selection_strategy import SelectionStrategy
from src.core.store import Store
from src.execution.sandbox_runner import SandboxRunner
from src.llm.client import LLMClient


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Automated AI Scientist research loop."
    )
    parser.add_argument(
        "--request",
        required=True,
        help="Research request or objective to investigate.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to loop configuration YAML (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=Path("configs/models.yaml"),
        help="Path to LLM models configuration YAML (default: configs/models.yaml).",
    )
    parser.add_argument(
        "--loop-mode",
        choices=("baseline", "proposed"),
        default=None,
        help="Override loop_mode from config ('baseline' or 'proposed').",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Override max_iterations from config.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Override run_dir from config.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enable Co-pilot human approval gates between steps.",
    )
    return parser


def _print_summary(records: list[IterationRecord]) -> None:
    if not records:
        print("No iterations were completed.")
        return
    print(f"\nCompleted {len(records)} iteration(s) in '{records[0].loop_mode}' mode:")
    for record in records:
        result = record.results[0] if record.results else None
        review = record.reviews[0] if record.reviews else None
        budget_snap = record.budget_snapshot
        budget_str = (
            f" calls={budget_snap.llm_calls_used} exps={budget_snap.experiments_used}"
            if budget_snap is not None
            else ""
        )
        if result is None:
            print(f"  Iteration {record.index}: skipped / awaiting approval.{budget_str}")
            continue
        status = "OK" if result.success else "FAILED"
        delta = compute_metric_delta(result, record.plan)
        delta_str = f" delta={delta:+.4f}" if delta is not None else ""
        score_str = (
            f"{review.score:.1f}/10 (accepted={review.accepted})"
            if review
            else "no review"
        )
        print(
            f"  Iteration {record.index}: idea={result.idea_id} status={status} "
            f"metrics={result.metrics}{delta_str} review={score_str}{budget_str}"
        )


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = _load_yaml(args.config)
    loop_mode: LoopMode = args.loop_mode or cfg.get("loop_mode", "baseline")
    max_iterations: int = (
        args.max_iterations
        if args.max_iterations is not None
        else int(cfg.get("max_iterations", 3))
    )
    ideas_per_iteration = int(cfg.get("ideas_per_iteration", 3))
    selection_mode = str(cfg.get("selection_strategy", "novelty_first"))
    run_dir = (
        Path(args.run_dir)
        if args.run_dir is not None
        else Path(cfg.get("run_dir", "runs"))
    )
    template_dir = Path(cfg.get("template_dir", "benchmarks/f_mnist"))
    source_path = template_dir / "train.py"

    budget_cfg = cfg.get("budget", {}) if isinstance(cfg.get("budget"), dict) else {}
    sandbox_cfg = cfg.get("sandbox", {}) if isinstance(cfg.get("sandbox"), dict) else {}

    llm_client = LLMClient(config_path=args.models_config)
    budget = Budget(
        max_llm_calls=int(budget_cfg.get("max_llm_calls", 50)),
        max_experiments=int(budget_cfg.get("max_experiments", 10)),
    )
    store = Store(run_dir=run_dir)
    selection_strategy = SelectionStrategy(mode=selection_mode)
    sandbox = SandboxRunner()
    timeout_seconds = int(sandbox_cfg.get("timeout_seconds", 120))

    manager = IterationManager(
        planner=Planner(llm_client=llm_client),
        idea_generator=IdeaGenerator(llm_client=llm_client),
        novelty_checker=NoveltyChecker(llm_client=llm_client),
        experiment_agent=ExperimentAgent(
            llm=llm_client, sandbox=sandbox, timeout_seconds=timeout_seconds
        ),
        review_agent=ReviewAgent(llm=llm_client),
        selection_strategy=selection_strategy,
        store=store,
        budget=budget,
        llm_client=llm_client,
        source_path=source_path,
        max_iterations=max_iterations,
        ideas_per_iteration=ideas_per_iteration,
        loop_mode=loop_mode,
        auto_approve=not args.interactive,
    )

    records = manager.run(args.request)
    _print_summary(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
