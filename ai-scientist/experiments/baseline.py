"""Baseline experiment.

Reference experiment that establishes the canonical shape every experiment
should follow: a single callable that accepts configuration and returns metrics.
It serves as the template the Experiment Agent runs first and new experiments
are modeled after.

Phase 1 note: :func:`run_baseline` raises ``NotImplementedError`` - no ML code
executes.
"""

from __future__ import annotations


def run_baseline(config: dict[str, object] | None = None) -> dict[str, float]:
    """Run the baseline experiment.

    Args:
        config: Optional experiment configuration.

    Returns:
        A mapping of metric name to value.

    Raises:
        NotImplementedError: Baseline logic is defined in a later phase.
    """
    raise NotImplementedError("run_baseline is not implemented yet.")
