"""Select candidate ideas using novelty assessments and review history."""

from src.core.schema import NoveltyAssessment, ResearchIdea, Review


class SelectionStrategy:
    def select(
        self,
        ideas: list[ResearchIdea],
        novelty_assessments: list[NoveltyAssessment],
        reviews: list[Review],
    ) -> ResearchIdea | None:
        raise NotImplementedError("Idea selection is not implemented yet.")
