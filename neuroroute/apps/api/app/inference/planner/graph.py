"""Dynamic Execution Graph Planner and DAG Validator."""
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.inference.analyzer.analyzer import RequestAnalysis
from app.inference.complexity.estimator import ComplexityEstimate


@dataclass
class GraphNode:
    node_key: str
    node_type: str
    label: str
    depends_on: List[str] = field(default_factory=list)
    condition: Optional[str] = None
    timeout_seconds: float = 15.0
    max_retries: int = 1
    config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    source_node_key: str
    target_node_key: str
    condition_label: str = ""


@dataclass
class ExecutionPlan:
    nodes: List[GraphNode]
    edges: List[GraphEdge]
    max_depth: int = 12
    max_nodes: int = 25


class GraphValidationError(ValueError):
    pass


class GraphValidator:
    """Validates DAG acyclicity, dependencies, depth, and node-count limits."""

    def validate(self, plan: ExecutionPlan) -> List[List[str]]:
        if len(plan.nodes) > plan.max_nodes:
            raise GraphValidationError(f"Graph exceeds max_nodes ({len(plan.nodes)} > {plan.max_nodes}).")

        node_map = {n.node_key: n for n in plan.nodes}
        if len(node_map) != len(plan.nodes):
            raise GraphValidationError("Duplicate node_key detected in execution plan.")

        indegree: Dict[str, int] = {n.node_key: 0 for n in plan.nodes}
        adj: Dict[str, List[str]] = defaultdict(list)

        for n in plan.nodes:
            for dep in n.depends_on:
                if dep not in node_map:
                    raise GraphValidationError(f"Node '{n.node_key}' depends on unknown node '{dep}'.")
                adj[dep].append(n.node_key)
                indegree[n.node_key] += 1

        # Kahn's algorithm producing parallel execution waves
        waves: List[List[str]] = []
        queue = deque([k for k, deg in indegree.items() if deg == 0])
        visited = 0

        while queue:
            wave = list(queue)
            queue.clear()
            waves.append(wave)
            for u in wave:
                visited += 1
                for v in adj[u]:
                    indegree[v] -= 1
                    if indegree[v] == 0:
                        queue.append(v)

        if visited != len(plan.nodes):
            raise GraphValidationError("Cycle detected in execution graph; only acyclic DAGs are permitted.")
        if len(waves) > plan.max_depth:
            raise GraphValidationError(f"Graph depth {len(waves)} exceeds max_depth ({plan.max_depth}).")

        return waves


class DynamicGraphPlanner:
    """Constructs a tailored DAG per request based on analysis, complexity, and policy."""

    def plan(
        self,
        analysis: RequestAnalysis,
        complexity: ComplexityEstimate,
        enable_rag: bool = False,
        enable_tools: bool = False,
        enable_verification: bool = False,
        enable_escalation: bool = True,
    ) -> ExecutionPlan:
        nodes: List[GraphNode] = [
            GraphNode("request_received", "entry", "Request Received", depends_on=[]),
            GraphNode("analysis", "analyzer", "Request Analyzer", depends_on=["request_received"]),
            GraphNode("complexity", "complexity", "Complexity Estimator", depends_on=["analysis"]),
            GraphNode("routing_decision", "selector", "Adaptive Model Selector", depends_on=["complexity"]),
        ]

        pre_model_deps: List[str] = ["routing_decision"]

        if analysis.modality != "text":
            nodes.append(
                GraphNode(
                    "multimodal_processing",
                    "multimodal",
                    f"Multimodal Router ({analysis.modality})",
                    depends_on=["routing_decision"],
                )
            )
            pre_model_deps.append("multimodal_processing")

        if enable_rag:
            nodes.append(
                GraphNode(
                    "rag_retrieval",
                    "rag",
                    "Knowledge Retrieval (RAG)",
                    depends_on=["routing_decision"],
                )
            )
            pre_model_deps.append("rag_retrieval")

        if enable_tools and analysis.suggested_tools:
            nodes.append(
                GraphNode(
                    "tool_execution",
                    "tools",
                    f"Tool Router ({', '.join(analysis.suggested_tools)})",
                    depends_on=["routing_decision"],
                )
            )
            pre_model_deps.append("tool_execution")

        # Keep clean dependency list (avoid redundant routing_decision if parallel branches exist)
        if len(pre_model_deps) > 1:
            model_deps = [d for d in pre_model_deps if d != "routing_decision"]
        else:
            model_deps = ["routing_decision"]

        nodes.append(
            GraphNode(
                "model_execution",
                "model",
                f"Model Execution ({complexity.band})",
                depends_on=model_deps,
                max_retries=2,
            )
        )

        final_deps = ["model_execution"]
        if enable_verification:
            nodes.append(
                GraphNode(
                    "verification",
                    "verification",
                    "Independent Verification",
                    depends_on=["model_execution"],
                )
            )
            final_deps = ["verification"]
            if enable_escalation:
                nodes.append(
                    GraphNode(
                        "escalation",
                        "escalation",
                        "Escalation Controller",
                        depends_on=["verification"],
                        condition="verification_failed",
                    )
                )
                final_deps = ["escalation"]

        nodes.append(
            GraphNode(
                "response_complete",
                "terminal",
                "Response Completion",
                depends_on=final_deps,
            )
        )

        edges: List[GraphEdge] = []
        for n in nodes:
            for dep in n.depends_on:
                edges.append(
                    GraphEdge(
                        source_node_key=dep,
                        target_node_key=n.node_key,
                        condition_label=n.condition or "",
                    )
                )

        return ExecutionPlan(nodes=nodes, edges=edges)
