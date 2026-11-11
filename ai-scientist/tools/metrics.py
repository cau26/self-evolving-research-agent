"""Evaluation metrics.

Houses reusable functions for scoring experiment outputs (accuracy, loss, and
similar measures). Keeping metrics in one module lets both the Experiment Agent
and the Reviewer Agent share identical definitions.

Phase 1 note: functions are declared as placeholders and raise
``NotImplementedError``.
"""

from __future__ import annotations


def accuracy(predictions: list[float], targets: list[float]) -> float:
    """Compute a classification/regression accuracy score.

    Raises:
        NotImplementedError: Metric logic is defined in a later phase.
    """
    raise NotImplementedError("metrics.accuracy is not implemented yet.")


def summarize(metrics: dict[str, float]) -> dict[str, float]:
    """Aggregate raw metrics into a summary (e.g. mean, best).

    Raises:
        NotImplementedError: Summary logic is defined in a later phase.
    """
    raise NotImplementedError("metrics.summarize is not implemented yet.")
