"""Adaptive Model Selector with weighted multi-objective scoring and explainability."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.inference.analyzer.analyzer import RequestAnalysis
from app.inference.complexity.estimator import ComplexityEstimate
from app.inference.registry.service import ModelRegistryService


@dataclass
class SelectionResult:
    target_category: str
    ranked_models: List[Dict[str, Any]]
    selected_model: Dict[str, Any]
    selection_reason: str
    score_breakdown: List[Dict[str, Any]]


DEFAULT_WEIGHTS = {
    "quality": 0.35,
    "latency": 0.25,
    "cost": 0.20,
    "task_compatibility": 0.10,
    "availability": 0.10,
}


class AdaptiveModelSelector:
    def __init__(self, registry: ModelRegistryService) -> None:
        self.registry = registry

    def select(
        self,
        organization_id: str,
        analysis: RequestAnalysis,
        complexity: ComplexityEstimate,
        policy_config: Optional[Dict[str, Any]] = None,
        manual_category: Optional[str] = None,
        manual_model_id: Optional[str] = None,
    ) -> SelectionResult:
        cfg = policy_config or {}
        weights = cfg.get("weights") or DEFAULT_WEIGHTS
        preferred_providers = [p.lower() for p in (cfg.get("preferred_providers") or [])]
        fallback_providers = [p.lower() for p in (cfg.get("fallback_providers") or ["local"])]

        target_category = manual_category or complexity.band
        all_models = self.registry.list_models(organization_id=organization_id, enabled_only=True)

        if manual_model_id:
            exact = [m for m in all_models if m["id"] == manual_model_id or m["model_identifier"] == manual_model_id]
            if exact:
                chosen = exact[0]
                others = [m for m in all_models if m["id"] != chosen["id"] and analysis.modality in m.get("modalities", ["text"])]
                return SelectionResult(
                    target_category=chosen["category"],
                    ranked_models=[chosen] + others,
                    selected_model=chosen,
                    selection_reason=f"Manual override selected '{chosen['display_name']}' ({chosen['provider']}).",
                    score_breakdown=[{"model": chosen["model_identifier"], "score": 1.0, "manual": True}],
                )

        # Filter by modality & category
        modality_ok = [m for m in all_models if analysis.modality in m.get("modalities", ["text"])]
        if not modality_ok:
            modality_ok = all_models

        candidates = [m for m in modality_ok if m["category"] == target_category]
        if not candidates:
            candidates = modality_ok

        # Normalization bounds
        max_lat = max((float(m["estimated_latency_ms"]) for m in candidates), default=1000.0) or 1000.0
        max_cost = max((float(m["input_cost_per_1k"]) + float(m["output_cost_per_1k"]) for m in candidates), default=0.01) or 0.01

        scored = []
        for m in candidates:
            is_configured = self.registry.is_provider_configured(organization_id, m["provider"])
            circuit_closed = m.get("circuit_state", "closed") != "open"
            availability = 1.0 if (is_configured and circuit_closed and m["health_status"] != "unhealthy") else 0.15

            quality = float(m.get("quality_prior", 0.75))
            lat_pref = max(0.0, 1.0 - (float(m["estimated_latency_ms"]) / max_lat))
            total_cost = float(m["input_cost_per_1k"]) + float(m["output_cost_per_1k"])
            cost_pref = max(0.0, 1.0 - (total_cost / max_cost))

            caps = set(m.get("capabilities") or [])
            task_compat = 1.0 if (analysis.task_category in caps or "text" in caps) else 0.5
            if analysis.requires_tools and "tools" in caps:
                task_compat = min(1.0, task_compat + 0.1)

            pref_bonus = 0.08 if m["provider"] in preferred_providers else 0.0

            total_score = (
                float(weights.get("quality", 0.35)) * quality
                + float(weights.get("latency", 0.25)) * lat_pref
                + float(weights.get("cost", 0.20)) * cost_pref
                + float(weights.get("task_compatibility", 0.10)) * task_compat
                + float(weights.get("availability", 0.10)) * availability
                + pref_bonus
            )
            scored.append((round(total_score, 4), is_configured, m, {
                "model": m["model_identifier"],
                "provider": m["provider"],
                "score": round(total_score, 4),
                "configured": is_configured,
                "quality": quality,
                "latency_pref": round(lat_pref, 3),
                "cost_pref": round(cost_pref, 3),
            }))

        # Sort by configured status first (so runnable models rank above unconfigured), then score
        scored.sort(key=lambda x: (1 if x[1] else 0, x[0]), reverse=True)
        ranked = [item[2] for item in scored]
        breakdown = [item[3] for item in scored]

        # Append fallback models from other categories if needed
        seen_ids = {m["id"] for m in ranked}
        for fb in modality_ok:
            if fb["id"] not in seen_ids and fb["provider"] in fallback_providers:
                ranked.append(fb)
                seen_ids.add(fb["id"])

        chosen = ranked[0]
        reason = (
            f"Selected '{chosen['display_name']}' ({chosen['provider']}/{chosen['category']}) "
            f"for {analysis.task_category} (complexity {complexity.score}/10, score={breakdown[0]['score']})."
        )
        return SelectionResult(
            target_category=target_category,
            ranked_models=ranked,
            selected_model=chosen,
            selection_reason=reason,
            score_breakdown=breakdown,
        )
