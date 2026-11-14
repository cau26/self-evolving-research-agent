"""Prepare experiments and delegate execution to the sandbox runner."""

from src.core.schema import ExperimentResult, ResearchIdea


class ExperimentAgent:
    def run(self, idea: ResearchIdea) -> ExperimentResult:
        raise NotImplementedError("Experiment orchestration is not implemented yet.")
