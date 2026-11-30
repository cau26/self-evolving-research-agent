"""Shared Fashion-MNIST cache used by the baseline and by sandbox copies.

A copied train.py must not store data next to itself. That path is empty, so
torchvision downloads the dataset again on every research iteration.
"""

from __future__ import annotations

import os
from pathlib import Path


def resolve_data_dir(script_file: str | Path | None = None) -> Path:
    """Return the Fashion-MNIST root directory.

    Resolution order:
    1. ``FMNIST_DATA_DIR`` when it is set (sandbox exports the shared cache).
    2. ``benchmarks/f_mnist/data`` found by walking parents of ``script_file``.
    3. A ``data`` directory next to ``script_file``.
    """
    override = os.environ.get("FMNIST_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()

    here = Path(script_file).resolve() if script_file is not None else Path(__file__).resolve()
    for parent in here.parents:
        benchmark_dir = parent / "benchmarks" / "f_mnist"
        if (benchmark_dir / "train.py").is_file() or (benchmark_dir / "data").is_dir():
            return (benchmark_dir / "data").resolve()
    return (here.parent / "data").resolve()
