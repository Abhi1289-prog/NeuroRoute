"""End-to-end Inference Orchestrator tying together Analyzer, Complexity, Selector, Planner, Executor, RAG, Tools, Verification, Escalation, and Persistence."""
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.api.v1.routing import get_active_routing_policy
from app.inference.analyzer.analyzer import RequestAnalyzer
from app.inference.budgets.manager import BudgetTracker, ExecutionBudget
from app.inference.complexity.estimator import ComplexityEstimator
from app.inference.escalation.controller import EscalationController
from app.inference.executor.executor import DynamicGraphExecutor
from app.inference.multimodal.router import MultimodalRouter
from app.inference.planner.graph import DynamicGraphPlanner
from app.inference.rag.decision import RagDecisionEngine
from app.inference.rag.service import RagService
from app.inference.registry.service import ModelRegistryService
from app.inference.selector.selector import AdaptiveModelSelector
from app.inference.tools.router import ToolRouter
from app.inference.verification.evaluator import QualityEvaluator
from app.security.deps import TenantPrincipal


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class InferenceOrchestrator:
    def __init__(self, db: Any, settings: Any, circuit_breaker: Any) -> None:
        self.db = db
        self.settings = settings
        self.registry = ModelRegistryService(db, settings, circuit_breaker)
        self.analyzer = RequestAnalyzer()
        self.estimator = ComplexityEstimator()
        self.selector = AdaptiveModelSelector(self.registry)
        self.planner = DynamicGraphPlanner()
        self.executor = DynamicGraphExecutor()
        self.rag = RagService(db)
        self.rag_decider = RagDecisionEngine()
        self.tools = ToolRouter()
        self.multimodal = MultimodalRouter()
        self.evaluator = QualityEvaluator()
        self.escalator = EscalationController()

    async def run(
        self,
        principal: TenantPrincipal,
        prompt: str,
        system_prompt: str = "",
        modality: str = "text",
        routing_mode: Optional[str] = None,
        model_category: Optional[str] = None,
        model_id: Optional[str] = None,
        rag_enabled: Optional[bool] = None,
        tools_enabled: Optional[bool] = None,
        verification_enabled: Optional[bool] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.2,
        max_cost_usd: Optional[float] = None,
        max_latency_ms: Optional[float] = None,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        # 1. Idempotency lookup
        if idempotency_key:
            existing_req = self.db.fetch_one(
                "SELECT id FROM inference_requests WHERE project_id = ? AND idempotency_key = ?",
                (principal.project_id, idempotency_key),
            )
            if existing_req:
                return self.get_request_result(principal.organization_id, existing_req["id"])

        t_start = time.perf_counter()
        policy = get_active_routing_policy(self.db, principal.project_id)
        cfg = policy["config"]
        effective_mode = routing_mode or policy.get("mode", "automatic")

        has_kb = self.rag.has_knowledge_sources(principal.organization_id, principal.project_id)
        analysis = self.analyzer.analyze(
            prompt=prompt,
            modality=modality,
            has_knowledge_sources=has_kb,
            rag_enabled=rag_enabled,
            tools_enabled=tools_enabled if tools_enabled is not None else (False if cfg.get("tool_rule") == "never" else None),
        )
        rag_decision = self.rag_decider.decide(
            rag_service=self.rag,
            organization_id=principal.organization_id,
            project_id=principal.project_id,
            prompt=prompt,
            analysis=analysis,
            rag_enabled=rag_enabled,
            policy_rag_rule=str(cfg.get("rag_rule", "auto")),
        )
        analysis.requires_rag = rag_decision.should_use_rag
        complexity = self.estimator.estimate(analysis, thresholds=cfg.get("complexity_thresholds"))

        manual_cat = model_category if (effective_mode == "manual" or model_category) else None
        manual_mid = model_id if (effective_mode == "manual" or model_id) else None
        selection = self.selector.select(
            organization_id=principal.organization_id,
            analysis=analysis,
            complexity=complexity,
            policy_config=cfg,
            manual_category=manual_cat,
            manual_model_id=manual_mid,
        )

        use_verif = (
            verification_enabled
            if verification_enabled is not None
            else (analysis.requires_rag or analysis.requires_tools or analysis.risk_level != "low" or complexity.score >= 5.0)
        )
        plan = self.planner.plan(
            analysis=analysis,
            complexity=complexity,
            enable_rag=rag_decision.should_use_rag,
            enable_tools=analysis.requires_tools,
            enable_verification=use_verif,
            enable_escalation=int(cfg.get("max_escalations", 1)) > 0,
        )

        budget = BudgetTracker(
            ExecutionBudget(
                max_cost_usd=max_cost_usd or float(cfg.get("max_cost_usd", 0.25)),
                max_tokens=max_tokens or int(cfg.get("max_tokens", 4096)),
                max_latency_ms=max_latency_ms or float(cfg.get("max_latency_ms", 15000.0)),
                max_retries=int(cfg.get("max_retries", 2)),
            )
        )

        request_id = f"req_{uuid.uuid4().hex[:16]}"
        execution_id = f"exec_{uuid.uuid4().hex[:16]}"
        now = _utc_now()

        # Persist initial request & execution
        self.db.execute(
            """
            INSERT INTO inference_requests (
                id, organization_id, project_id, api_key_id, user_id, idempotency_key,
                prompt_preview, modality, task_category, complexity_score, routing_mode,
                routing_policy_id, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)
            """,
            (
                request_id,
                principal.organization_id,
                principal.project_id,
                principal.api_key_id,
                principal.user_id,
                idempotency_key,
                prompt[:240],
                analysis.modality,
                analysis.task_category,
                complexity.score,
                effective_mode,
                policy.get("id"),
                now,
            ),
        )
        self.db.execute(
            """
            INSERT INTO executions (
                id, request_id, organization_id, project_id, selected_model_id,
                selected_provider, selection_reason, status, started_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)
            """,
            (
                execution_id,
                request_id,
                principal.organization_id,
                principal.project_id,
                selection.selected_model["id"],
                selection.selected_model["provider"],
                selection.selection_reason,
                now,
            ),
        )

        ctx: Dict[str, Any] = {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "analysis": analysis,
            "complexity": complexity,
            "selection": selection,
            "rag_chunks": [],
            "tool_results": [],
            "model_response": None,
            "chosen_model": selection.selected_model,
            "verification_result": None,
            "escalated": False,
            "escalation_count": 0,
            "escalation_reason": "",
            "fallback_errors": [],
        }

        async def handle_entry(node, c):
            return {"request_id": request_id, "char_length": analysis.char_length}

        async def handle_analyzer(node, c):
            return {
                "task_category": analysis.task_category,
                "modality": analysis.modality,
                "risk_level": analysis.risk_level,
                "requires_rag": analysis.requires_rag,
                "rag_decision": rag_decision.to_dict(),
                "requires_tools": analysis.requires_tools,
                "prompt_injection_detected": analysis.prompt_injection_detected,
            }

        async def handle_complexity(node, c):
            return {"score": complexity.score, "band": complexity.band, "features": complexity.features}

        async def handle_selector(node, c):
            return {
                "selected_model": selection.selected_model["model_identifier"],
                "provider": selection.selected_model["provider"],
                "category": selection.target_category,
                "reason": selection.selection_reason,
            }

        async def handle_multimodal(node, c):
            return self.multimodal.validate_and_prepare(analysis.modality, selection.selected_model)

        async def handle_rag(node, c):
            chunks = rag_decision.candidate_chunks or self.rag.retrieve(
                principal.organization_id, principal.project_id, prompt, top_k=3
            )
            c["rag_chunks"] = chunks
            return {
                "retrieved_count": len(chunks),
                "decision_mode": rag_decision.mode,
                "decision_reason": rag_decision.reason,
                "sources": [
                    {"filename": ch["filename"], "chunk_index": ch["chunk_index"], "score": ch["score"]}
                    for ch in chunks
                ],
            }

        async def handle_tools(node, c):
            results = []
            for tool_name in analysis.suggested_tools:
                if not budget.can_call_tool():
                    break
                budget.tool_calls += 1
                res = await self.tools.execute_tool(tool_name, prompt)
                results.append(res)
                self.db.execute(
                    """
                    INSERT INTO tool_executions (id, execution_id, tool_name, status, latency_ms, input_json, output_json, error_message, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        execution_id,
                        tool_name,
                        res.get("status", "completed"),
                        float(res.get("latency_ms", 0.0)),
                        json.dumps(res.get("input", {})),
                        json.dumps(res.get("output", {})),
                        res.get("error", ""),
                        _utc_now(),
                    ),
                )
            c["tool_results"] = results
            return {"tools_executed": [r["tool"] for r in results]}

        def _build_grounded_system_prompt(c) -> tuple[str, str, str]:
            rag_text = "\n".join(
                f"[{ch['filename']}#{ch['chunk_index']}] {ch['content']}" for ch in c["rag_chunks"]
            )
            tool_text = json.dumps(c["tool_results"]) if c["tool_results"] else ""
            parts = []
            if system_prompt:
                parts.append(system_prompt)
            if rag_text:
                parts.append(
                    "Use the following retrieved project knowledge to answer accurately and cite sources when relevant:\n"
                    + rag_text
                )
            if tool_text:
                parts.append("Verified tool execution outputs:\n" + tool_text)
            return "\n\n".join(parts), rag_text, tool_text

        async def handle_model(node, c):
            if not budget.can_call_model():
                raise RuntimeError(f"Budget exhausted before model call: {budget.exhausted_reason}")
            effective_sys, rag_text, tool_text = _build_grounded_system_prompt(c)
            resp, chosen, errs = await self.registry.execute_with_fallback(
                organization_id=principal.organization_id,
                candidates=selection.ranked_models,
                prompt=prompt,
                system_prompt=effective_sys,
                max_tokens=min(max_tokens or 1024, budget.budget.max_tokens),
                temperature=temperature,
                metadata={"rag_context": rag_text, "tool_results": tool_text},
            )
            budget.record_model_usage(resp.total_tokens, resp.cost_usd)
            c["model_response"] = resp
            c["chosen_model"] = chosen
            c["fallback_errors"].extend(errs)
            return {
                "model": chosen["model_identifier"],
                "provider": chosen["provider"],
                "tokens": resp.total_tokens,
                "cost_usd": resp.cost_usd,
                "latency_ms": resp.latency_ms,
            }

        async def handle_verification(node, c):
            resp = c["model_response"]
            verif = self.evaluator.evaluate(
                prompt=prompt,
                output_text=resp.output_text if resp else "",
                rag_chunks=c["rag_chunks"],
                tool_results=c["tool_results"],
                strictness=cfg.get("verification_strictness", "standard"),
                risk_level=analysis.risk_level,
                threshold=float(cfg.get("escalation_threshold", 0.65)),
            )
            c["verification_result"] = verif
            return verif

        async def handle_escalation(node, c):
            if not budget.can_call_model():
                c["escalation_reason"] = f"Skipped escalation: {budget.exhausted_reason}"
                return {"escalated": False, "reason": c["escalation_reason"]}
            all_models = self.registry.list_models(organization_id=principal.organization_id, enabled_only=True)
            next_model = self.escalator.pick_escalation_candidate(
                all_models,
                c["chosen_model"],
                lambda p: self.registry.is_provider_configured(principal.organization_id, p),
            )
            if not next_model:
                c["escalation_reason"] = "No higher-tier configured model available."
                return {"escalated": False, "reason": c["escalation_reason"]}

            effective_sys, rag_text, tool_text = _build_grounded_system_prompt(c)
            resp, chosen, errs = await self.registry.execute_with_fallback(
                organization_id=principal.organization_id,
                candidates=[next_model],
                prompt=prompt,
                system_prompt=effective_sys,
                max_tokens=min(max_tokens or 1024, budget.budget.max_tokens),
                temperature=temperature,
                metadata={"rag_context": rag_text, "tool_results": tool_text},
            )
            budget.record_model_usage(resp.total_tokens, resp.cost_usd)
            c["model_response"] = resp
            c["chosen_model"] = chosen
            c["escalated"] = True
            c["escalation_count"] += 1
            c["escalation_reason"] = f"Escalated from {selection.selected_model['model_identifier']} to {chosen['model_identifier']} due to verification score."
            c["verification_result"] = self.evaluator.evaluate(
                prompt=prompt,
                output_text=resp.output_text,
                rag_chunks=c["rag_chunks"],
                tool_results=c["tool_results"],
                strictness=cfg.get("verification_strictness", "standard"),
                risk_level=analysis.risk_level,
                threshold=float(cfg.get("escalation_threshold", 0.65)),
            )
            return {"escalated": True, "new_model": chosen["model_identifier"], "reason": c["escalation_reason"]}

        async def handle_terminal(node, c):
            return {"completed": True}

        handlers = {
            "entry": handle_entry,
            "analyzer": handle_analyzer,
            "complexity": handle_complexity,
            "selector": handle_selector,
            "multimodal": handle_multimodal,
            "rag": handle_rag,
            "tools": handle_tools,
            "model": handle_model,
            "verification": handle_verification,
            "escalation": handle_escalation,
            "terminal": handle_terminal,
        }

        traces = await self.executor.execute(plan, handlers, ctx, budget)
        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        resp = ctx["model_response"]
        chosen = ctx["chosen_model"]
        verif = ctx["verification_result"]
        completed_at = _utc_now()
        final_status = "completed" if resp is not None else "failed"
        qualified = bool(budget.exhausted_reason)

        citations = [
            {
                "document_id": ch["document_id"],
                "filename": ch["filename"],
                "chunk_index": ch["chunk_index"],
                "score": ch["score"],
            }
            for ch in ctx["rag_chunks"]
        ]

        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE inference_requests SET status = ? WHERE id = ?",
                (final_status, request_id),
            )
            conn.execute(
                """
                UPDATE executions SET
                    selected_model_id = ?, selected_provider = ?, status = ?,
                    escalated = ?, escalation_count = ?, escalation_reason = ?,
                    budget_exhausted = ?, total_latency_ms = ?, total_tokens = ?,
                    estimated_cost_usd = ?, cost_is_approximate = ?, completed_at = ?
                WHERE id = ?
                """,
                (
                    chosen["id"],
                    chosen["provider"],
                    final_status,
                    1 if ctx["escalated"] else 0,
                    ctx["escalation_count"],
                    ctx["escalation_reason"],
                    1 if qualified else 0,
                    total_latency_ms,
                    budget.tokens,
                    budget.cost_usd,
                    1 if (resp and resp.cost_is_approximate) else 0,
                    completed_at,
                    execution_id,
                ),
            )
            for tr in traces:
                conn.execute(
                    """
                    INSERT INTO execution_nodes (
                        id, execution_id, node_key, node_type, label, status, latency_ms,
                        input_json, output_json, metadata_json, error_message, started_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        execution_id,
                        tr.node_key,
                        tr.node_type,
                        tr.label,
                        tr.status,
                        tr.latency_ms,
                        json.dumps(tr.input_data),
                        json.dumps(tr.output_data),
                        json.dumps(tr.metadata),
                        tr.error_message,
                        tr.started_at,
                        tr.completed_at,
                    ),
                )
            for edge in plan.edges:
                conn.execute(
                    """
                    INSERT INTO execution_edges (id, execution_id, source_node_key, target_node_key, condition_label)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (str(uuid.uuid4()), execution_id, edge.source_node_key, edge.target_node_key, edge.condition_label),
                )
            if resp:
                conn.execute(
                    """
                    INSERT INTO inference_responses (
                        id, request_id, execution_id, output_text, citations_json, qualified, qualification_reason, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        request_id,
                        execution_id,
                        resp.output_text,
                        json.dumps(citations),
                        1 if qualified else 0,
                        budget.exhausted_reason or "",
                        completed_at,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO usage_records (
                        id, organization_id, project_id, execution_id, model_id, provider,
                        prompt_tokens, completion_tokens, total_tokens, cost_usd, cost_is_approximate, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        principal.organization_id,
                        principal.project_id,
                        execution_id,
                        chosen["id"],
                        chosen["provider"],
                        resp.prompt_tokens,
                        resp.completion_tokens,
                        resp.total_tokens,
                        budget.cost_usd,
                        1 if resp.cost_is_approximate else 0,
                        completed_at,
                    ),
                )
            if verif:
                conn.execute(
                    """
                    INSERT INTO evaluation_results (
                        id, organization_id, project_id, execution_id,
                        evidence_support, verification_score, tool_validation,
                        consistency_score, completeness_score, overall_score,
                        passed, strictness, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        principal.organization_id,
                        principal.project_id,
                        execution_id,
                        verif["evidence_support"],
                        verif["verification_score"],
                        verif["tool_validation"],
                        verif["consistency_score"],
                        verif["completeness_score"],
                        verif["overall_score"],
                        1 if verif["passed"] else 0,
                        verif["strictness"],
                        verif["notes"],
                        completed_at,
                    ),
                )

        return {
            "request_id": request_id,
            "execution_id": execution_id,
            "status": final_status,
            "output": resp.output_text if resp else "",
            "model": {
                "id": chosen["id"],
                "identifier": chosen["model_identifier"],
                "display_name": chosen["display_name"],
                "provider": chosen["provider"],
                "category": chosen["category"],
                "selection_reason": selection.selection_reason,
            },
            "analysis": {
                "task_category": analysis.task_category,
                "complexity_score": complexity.score,
                "complexity_band": complexity.band,
                "modality": analysis.modality,
                "requires_rag": analysis.requires_rag,
                "requires_tools": analysis.requires_tools,
                "risk_level": analysis.risk_level,
            },
            "rag_decision": rag_decision.to_dict(),
            "usage": {
                "prompt_tokens": resp.prompt_tokens if resp else 0,
                "completion_tokens": resp.completion_tokens if resp else 0,
                "total_tokens": budget.tokens,
                "estimated_cost_usd": budget.cost_usd,
                "cost_is_approximate": bool(resp and resp.cost_is_approximate),
                "latency_ms": total_latency_ms,
            },
            "verification": verif,
            "citations": citations,
            "escalated": ctx["escalated"],
            "escalation_reason": ctx["escalation_reason"],
            "budget": budget.snapshot(),
            "graph": {
                "nodes": [
                    {
                        "node_key": tr.node_key,
                        "node_type": tr.node_type,
                        "label": tr.label,
                        "status": tr.status,
                        "latency_ms": tr.latency_ms,
                        "output": tr.output_data,
                        "error_message": tr.error_message,
                    }
                    for tr in traces
                ],
                "edges": [
                    {
                        "source": e.source_node_key,
                        "target": e.target_node_key,
                        "condition": e.condition_label,
                    }
                    for e in plan.edges
                ],
            },
        }

    def get_request_result(self, organization_id: str, request_id: str) -> Dict[str, Any]:
        req = self.db.fetch_one(
            "SELECT * FROM inference_requests WHERE id = ? AND organization_id = ?",
            (request_id, organization_id),
        )
        if not req:
            return {}
        exe = self.db.fetch_one("SELECT * FROM executions WHERE request_id = ?", (request_id,))
        resp = self.db.fetch_one("SELECT * FROM inference_responses WHERE request_id = ?", (request_id,))
        nodes = self.db.fetch_all(
            "SELECT node_key, node_type, label, status, latency_ms, output_json, error_message FROM execution_nodes WHERE execution_id = ?",
            (exe["id"],),
        ) if exe else []
        edges = self.db.fetch_all(
            "SELECT source_node_key AS source, target_node_key AS target, condition_label AS condition FROM execution_edges WHERE execution_id = ?",
            (exe["id"],),
        ) if exe else []
        return {
            "request_id": request_id,
            "execution_id": exe["id"] if exe else None,
            "status": req["status"],
            "output": resp["output_text"] if resp else "",
            "citations": json.loads(resp["citations_json"] or "[]") if resp else [],
            "usage": {
                "total_tokens": exe["total_tokens"] if exe else 0,
                "estimated_cost_usd": exe["estimated_cost_usd"] if exe else 0.0,
                "latency_ms": exe["total_latency_ms"] if exe else 0.0,
            },
            "graph": {"nodes": nodes, "edges": edges},
        }
