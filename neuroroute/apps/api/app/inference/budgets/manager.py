"""Execution budget configuration and runtime enforcement."""
import time
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class ExecutionBudget:
    max_cost_usd: float = 0.25
    max_tokens: int = 4096
    max_latency_ms: float = 15000.0
    max_nodes: int = 16
    max_model_calls: int = 3
    max_retries: int = 2
    max_tool_calls: int = 4


class BudgetTracker:
    def __init__(self, budget: ExecutionBudget) -> None:
        self.budget = budget
        self.started_at = time.perf_counter()
        self.cost_usd: float = 0.0
        self.tokens: int = 0
        self.nodes_executed: int = 0
        self.model_calls: int = 0
        self.retries: int = 0
        self.tool_calls: int = 0
        self.exhausted_reason: Optional[str] = None

    @property
    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started_at) * 1000.0, 2)

    def check_limits(self) -> Optional[str]:
        if self.cost_usd >= self.budget.max_cost_usd:
            self.exhausted_reason = f"max_cost_usd ({self.budget.max_cost_usd}) reached"
        elif self.tokens >= self.budget.max_tokens:
            self.exhausted_reason = f"max_tokens ({self.budget.max_tokens}) reached"
        elif self.elapsed_ms >= self.budget.max_latency_ms:
            self.exhausted_reason = f"max_latency_ms ({self.budget.max_latency_ms}) exceeded"
        elif self.nodes_executed >= self.budget.max_nodes:
            self.exhausted_reason = f"max_nodes ({self.budget.max_nodes}) reached"
        return self.exhausted_reason

    def can_call_model(self) -> bool:
        if self.model_calls >= self.budget.max_model_calls:
            self.exhausted_reason = f"max_model_calls ({self.budget.max_model_calls}) reached"
            return False
        return self.check_limits() is None

    def can_call_tool(self) -> bool:
        if self.tool_calls >= self.budget.max_tool_calls:
            self.exhausted_reason = f"max_tool_calls ({self.budget.max_tool_calls}) reached"
            return False
        return self.check_limits() is None

    def record_model_usage(self, tokens: int, cost_usd: float) -> None:
        self.model_calls += 1
        self.tokens += max(0, tokens)
        self.cost_usd = round(self.cost_usd + max(0.0, cost_usd), 8)

    def snapshot(self) -> Dict[str, object]:
        return {
            "cost_usd": self.cost_usd,
            "tokens": self.tokens,
            "elapsed_ms": self.elapsed_ms,
            "nodes_executed": self.nodes_executed,
            "model_calls": self.model_calls,
            "retries": self.retries,
            "tool_calls": self.tool_calls,
            "exhausted": self.exhausted_reason is not None,
            "exhausted_reason": self.exhausted_reason or "",
        }
