"""Budget counters and enforcement for research iterations."""

from dataclasses import dataclass

from src.core.schema import BudgetState


@dataclass
class Budget:
    """Track LLM call and experiment execution budgets."""

    max_llm_calls: int
    max_experiments: int
    llm_calls_used: int = 0
    experiments_used: int = 0

    def can_continue(self) -> bool:
        """Return True only when both LLM call and experiment budgets remain."""
        return (
            self.llm_calls_used < self.max_llm_calls
            and self.experiments_used < self.max_experiments
        )

    def record_llm_call(self, n: int = 1) -> None:
        """Increment the LLM call counter by a non-negative integer."""
        if n < 0:
            raise ValueError("n must be non-negative.")
        self.llm_calls_used += n

    def sync_llm_calls(self, total_calls: int) -> None:
        """Synchronize ``llm_calls_used`` with an authoritative client call counter."""
        if total_calls < 0:
            raise ValueError("total_calls must be non-negative.")
        if total_calls > self.llm_calls_used:
            self.llm_calls_used = total_calls

    def record_experiment(self, n: int = 1) -> None:
        """Increment the experiment counter by a non-negative integer."""
        if n < 0:
            raise ValueError("n must be non-negative.")
        self.experiments_used += n

    def to_budget_state(self, remaining_iterations: int) -> BudgetState:
        """Convert current budget counters into a schema-compatible BudgetState."""
        return BudgetState(
            remaining_iterations=max(0, remaining_iterations),
            llm_calls_used=self.llm_calls_used,
            experiments_used=self.experiments_used,
            max_llm_calls=self.max_llm_calls,
            max_experiments=self.max_experiments,
        )
