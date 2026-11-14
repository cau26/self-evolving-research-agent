"""Assess an idea against previously explored ideas."""

from src.core.schema import NoveltyAssessment, ResearchIdea


class NoveltyChecker:
    def run(
        self, idea: ResearchIdea, history: list[ResearchIdea]
    ) -> NoveltyAssessment:
        raise NotImplementedError("Novelty checking is not implemented yet.")
