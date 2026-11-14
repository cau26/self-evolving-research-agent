"""Fashion-MNIST evaluation interface."""

from pathlib import Path


def evaluate(checkpoint: Path) -> dict[str, float]:
    """Return evaluation metrics once evaluation is implemented."""
    raise NotImplementedError("Fashion-MNIST evaluation is not implemented yet.")
