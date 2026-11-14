"""Generate testable ideas from a research plan."""

from src.core.schema import ResearchIdea, ResearchPlan


class IdeaGenerator:
    def run(self, plan: ResearchPlan) -> list[ResearchIdea]:
        raise NotImplementedError("Idea generation is not implemented yet.")
