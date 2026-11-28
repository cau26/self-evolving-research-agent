"""Select candidate ideas using novelty assessments and review history."""

from __future__ import annotations

from src.core.schema import NoveltyAssessment, ResearchIdea, Review


class SelectionStrategy:
    """Pick the next unreviewed idea, prioritizing novel candidates."""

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
        for candidate in candidates:
            assessment = novelty_by_id.get(candidate.id)
            if assessment is not None and assessment.is_novel:
                return candidate

        return candidates[0]
