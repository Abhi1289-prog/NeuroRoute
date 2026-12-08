"""Async Dynamic Graph Executor with parallel wave execution, timeouts, retries, and node traces."""
import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List

from app.inference.budgets.manager import BudgetTracker
from app.inference.planner.graph import ExecutionPlan, GraphNode, GraphValidator


@dataclass
class NodeTrace:
    node_key: str
    node_type: str
    label: str
    status: str  # pending | running | completed | failed | skipped
    latency_ms: float = 0.0
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    error_message: str = ""
    started_at: str = ""
    completed_at: str = ""


NodeHandler = Callable[[GraphNode, Dict[str, Any]], Awaitable[Dict[str, Any]]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DynamicGraphExecutor:
    def __init__(self, validator: GraphValidator | None = None) -> None:
        self.validator = validator or GraphValidator()

    async def execute(
        self,
        plan: ExecutionPlan,
        handlers: Dict[str, NodeHandler],
        context: Dict[str, Any],
        budget: BudgetTracker,
    ) -> List[NodeTrace]:
        waves = self.validator.validate(plan)
        node_map = {n.node_key: n for n in plan.nodes}
        traces: Dict[str, NodeTrace] = {}

        async def _run_node(node: GraphNode) -> None:
            trace = NodeTrace(
                node_key=node.node_key,
                node_type=node.node_type,
                label=node.label,
                status="pending",
                started_at=_utc_now(),
            )

            # Check budget before running non-terminal nodes
            if node.node_type not in ("entry", "terminal") and budget.check_limits() is not None:
                trace.status = "skipped"
                trace.error_message = f"Skipped due to budget: {budget.exhausted_reason}"
                trace.completed_at = _utc_now()
                traces[node.node_key] = trace
                return

            # Conditional execution check
            if node.condition == "verification_failed":
                verif = context.get("verification_result") or {}
                if verif.get("passed", True):
                    trace.status = "skipped"
                    trace.metadata = {"reason": "verification_passed"}
                    trace.completed_at = _utc_now()
                    traces[node.node_key] = trace
                    return

            handler = handlers.get(node.node_type)
            if handler is None:
                trace.status = "completed"
                trace.completed_at = _utc_now()
                traces[node.node_key] = trace
                return

            trace.status = "running"
            t0 = time.perf_counter()
            last_err = ""
            attempts = max(1, node.max_retries if node.node_type == "model" else 1)

            for attempt in range(attempts):
                try:
                    output = await asyncio.wait_for(
                        handler(node, context),
                        timeout=node.timeout_seconds,
                    )
                    trace.status = "completed"
                    trace.output_data = output or {}
                    trace.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    trace.completed_at = _utc_now()
                    budget.nodes_executed += 1
                    traces[node.node_key] = trace
                    return
                except asyncio.CancelledError:
                    trace.status = "failed"
                    trace.error_message = "Execution cancelled"
                    trace.completed_at = _utc_now()
                    traces[node.node_key] = trace
                    raise
                except Exception as exc:
                    last_err = str(exc)
                    if attempt < attempts - 1:
                        budget.retries += 1
                        await asyncio.sleep(0.01 * (attempt + 1))

            trace.status = "failed"
            trace.error_message = last_err
            trace.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            trace.completed_at = _utc_now()
            traces[node.node_key] = trace

        for wave in waves:
            await asyncio.gather(*(_run_node(node_map[k]) for k in wave))

        return [traces[n.node_key] for n in plan.nodes]
