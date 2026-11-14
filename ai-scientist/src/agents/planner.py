"""Turn a research request into a structured plan."""

from src.core.schema import ResearchPlan


class Planner:
    def run(self, request: str) -> ResearchPlan:
        raise NotImplementedError("Research planning is not implemented yet.")
