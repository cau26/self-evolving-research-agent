"""Persistence interface for iteration records inside a run directory."""

from pathlib import Path

from src.core.schema import IterationRecord


class Store:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir

    def save(self, record: IterationRecord) -> None:
        raise NotImplementedError("Iteration persistence is not implemented yet.")

    def load_history(self) -> list[IterationRecord]:
        raise NotImplementedError("History loading is not implemented yet.")
