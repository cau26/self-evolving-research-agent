"""Fashion-MNIST training interface; does not download data or train a model.

The runnable reduced baseline lives at benchmarks/f_mnist/train.py.
"""

from pathlib import Path


def train(output_dir: Path) -> Path:
    """Return the checkpoint path once training is implemented."""
    raise NotImplementedError("Fashion-MNIST training is not implemented yet.")
