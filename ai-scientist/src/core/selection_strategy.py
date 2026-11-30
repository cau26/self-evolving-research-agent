"""Select candidate ideas using novelty assessments and review history."""

from __future__ import annotations

from src.core.schema import NoveltyAssessment, ResearchIdea, Review


class SelectionStrategy:
    """Pick the next unreviewed idea, prioritizing novel candidates."""

    SUPPORTED_MODES = {"novelty_first", "highest_score"}

    def __init__(self, mode: str = "novelty_first") -> None:
        normalized = (mode or "novelty_first").strip().lower()
        if normalized not in self.SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported selection_strategy '{mode}'. "
                f"Expected one of: {sorted(self.SUPPORTED_MODES)}."
            )
        self.mode = normalized

    def select(
        self,
        ideas: list[ResearchIdea],
        novelty_assessments: list[NoveltyAssessment],
        reviews: list[Review],
    ) -> ResearchIdea | None:
        """Select an unreviewed idea, preferring ideas marked ``is_novel=True``."""
        reviewed_ids = {review.idea_id for review in reviews}
        candidates = [idea for idea in ideas if idea.id not in reviewed_ids]
        if not candidates:
            return None

        novelty_by_id = {
            assessment.idea_id: assessment for assessment in novelty_assessments
        }
        novel_candidates = [
            candidate
            for candidate in candidates
            if (assessment := novelty_by_id.get(candidate.id)) is not None
            and assessment.is_novel
        ]
        pool = novel_candidates if novel_candidates else candidates

        if self.mode == "highest_score":
            # Prefer candidates that specify both a quantitative prediction and code plan.
            pool = sorted(
                pool,
                key=lambda idea: (
                    bool(idea.observable_prediction.strip()),
                    bool(idea.code_changes_plan.strip()),
                ),
                reverse=True,
            )

        return pool[0]
