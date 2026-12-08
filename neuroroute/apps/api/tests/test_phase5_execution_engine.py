"""Phase 5 Dynamic Execution Engine tests: Planner, Validator, Parallel Executor, Budgets."""
import asyncio
import sys
import unittest
from pathlib import Path

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.inference.analyzer.analyzer import RequestAnalyzer
from app.inference.budgets.manager import BudgetTracker, ExecutionBudget
from app.inference.complexity.estimator import ComplexityEstimator
from app.inference.executor.executor import DynamicGraphExecutor
from app.inference.planner.graph import (
    DynamicGraphPlanner,
    ExecutionPlan,
    GraphNode,
    GraphValidationError,
    GraphValidator,
)


class TestPhase5ExecutionEngine(unittest.TestCase):
    def test_dynamic_planner_builds_different_graphs(self) -> None:
        analyzer = RequestAnalyzer()
        estimator = ComplexityEstimator()
        planner = DynamicGraphPlanner()

        simple_a = analyzer.analyze("Hello, what is DNS?")
        simple_plan = planner.plan(simple_a, estimator.estimate(simple_a))
        simple_keys = {n.node_key for n in simple_plan.nodes}
        self.assertNotIn("rag_retrieval", simple_keys)
        self.assertNotIn("tool_execution", simple_keys)

        complex_a = analyzer.analyze("Calculate 25 * 40 and compare according to our docs", has_knowledge_sources=True)
        complex_plan = planner.plan(
            complex_a,
            estimator.estimate(complex_a),
            enable_rag=True,
            enable_tools=True,
            enable_verification=True,
        )
        complex_keys = {n.node_key for n in complex_plan.nodes}
        self.assertIn("rag_retrieval", complex_keys)
        self.assertIn("tool_execution", complex_keys)
        self.assertIn("verification", complex_keys)
        self.assertIn("escalation", complex_keys)

    def test_validator_rejects_cycles_and_excess_nodes(self) -> None:
        validator = GraphValidator()
        cyclic = ExecutionPlan(
            nodes=[
                GraphNode("a", "entry", "A", depends_on=["b"]),
                GraphNode("b", "model", "B", depends_on=["a"]),
            ],
            edges=[],
        )
        with self.assertRaises(GraphValidationError):
            validator.validate(cyclic)

        too_many = ExecutionPlan(
            nodes=[GraphNode(f"n{i}", "model", f"N{i}") for i in range(30)],
            edges=[],
            max_nodes=25,
        )
        with self.assertRaises(GraphValidationError):
            validator.validate(too_many)

    def test_parallel_executor_and_conditional_skip(self) -> None:
        analyzer = RequestAnalyzer()
        estimator = ComplexityEstimator()
        planner = DynamicGraphPlanner()
        a = analyzer.analyze("Calculate 12 * 12 using our docs", has_knowledge_sources=True)
        plan = planner.plan(a, estimator.estimate(a), enable_rag=True, enable_tools=True, enable_verification=True)

        async def ok_handler(node, ctx):
            if node.node_type == "verification":
                ctx["verification_result"] = {"passed": True, "overall_score": 0.92}
            return {"ok": True}

        handlers = {
            t: ok_handler
            for t in ("entry", "analyzer", "complexity", "selector", "rag", "tools", "model", "verification", "escalation", "terminal")
        }
        executor = DynamicGraphExecutor()
        budget = BudgetTracker(ExecutionBudget())
        traces = asyncio.run(executor.execute(plan, handlers, {}, budget))
        by_key = {t.node_key: t for t in traces}
        self.assertEqual(by_key["rag_retrieval"].status, "completed")
        self.assertEqual(by_key["tool_execution"].status, "completed")
        self.assertEqual(by_key["escalation"].status, "skipped")

    def test_budget_exhaustion_skips_downstream_nodes(self) -> None:
        plan = ExecutionPlan(
            nodes=[
                GraphNode("start", "entry", "Start"),
                GraphNode("step1", "model", "Step 1", depends_on=["start"]),
            ],
            edges=[],
        )
        budget = BudgetTracker(ExecutionBudget(max_cost_usd=0.01))
        budget.cost_usd = 0.02  # Already exhausted

        async def noop(node, ctx):
            return {}

        traces = asyncio.run(
            DynamicGraphExecutor().execute(plan, {"entry": noop, "model": noop}, {}, budget)
        )
        self.assertEqual(traces[1].status, "skipped")
        self.assertIn("budget", traces[1].error_message.lower())


if __name__ == "__main__":
    unittest.main()
