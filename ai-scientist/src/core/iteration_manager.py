"""Coordinate research iterations and stopping decisions."""

from src.core.schema import IterationRecord


class IterationManager:
    def run(self, request: str) -> list[IterationRecord]:
        raise NotImplementedError("The research loop is not implemented yet.")
