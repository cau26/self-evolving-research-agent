"""Evaluate experiment results and suggest the next research direction."""

from src.core.schema import ExperimentResult, Review


class ReviewAgent:
    def run(self, result: ExperimentResult) -> Review:
        raise NotImplementedError("Experiment review is not implemented yet.")
