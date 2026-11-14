"""Budget counters and the interface for enforcing research limits."""

from dataclasses import dataclass


@dataclass
class Budget:
    max_llm_calls: int
    max_experiments: int
    llm_calls_used: int = 0
    experiments_used: int = 0

    def can_continue(self) -> bool:
        raise NotImplementedError("Budget enforcement is not implemented yet.")
