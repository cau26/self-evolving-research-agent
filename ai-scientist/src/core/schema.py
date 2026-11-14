"""Minimal data contracts shared by agents and orchestration.

These dataclasses are containers only; validation can be added with the loop.
"""

from dataclasses import dataclass, field


@dataclass
class ResearchPlan:
    objective: str
    steps: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)


@dataclass
class ResearchIdea:
    id: str
    title: str
    hypothesis: str


@dataclass
class NoveltyAssessment:
    idea_id: str
    is_novel: bool
    rationale: str


@dataclass
class ExperimentResult:
    idea_id: str
    success: bool
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    logs: str = ""


@dataclass
class Review:
    idea_id: str
    score: float
    feedback: str
    accepted: bool = False


@dataclass
class IterationRecord:
    index: int
    plan: ResearchPlan
    ideas: list[ResearchIdea] = field(default_factory=list)
    novelty_assessments: list[NoveltyAssessment] = field(default_factory=list)
    results: list[ExperimentResult] = field(default_factory=list)
    reviews: list[Review] = field(default_factory=list)
