"""Confidence & evidence-driven Escalation Controller."""
from typing import Any, Dict, List, Optional

TIER_ORDER = ["small", "medium", "high", "premium"]


class EscalationController:
    def next_tier(self, current_category: str) -> Optional[str]:
        try:
            idx = TIER_ORDER.index(current_category)
            if idx + 1 < len(TIER_ORDER):
                return TIER_ORDER[idx + 1]
        except ValueError:
            return "high"
        return None

    def pick_escalation_candidate(
        self,
        all_models: List[Dict[str, Any]],
        current_model: Dict[str, Any],
        is_configured_fn,
    ) -> Optional[Dict[str, Any]]:
        next_cat = self.next_tier(current_model.get("category", "small"))
        if not next_cat:
            return None
        candidates = [
            m
            for m in all_models
            if m.get("category") == next_cat
            and m.get("is_enabled")
            and m.get("id") != current_model.get("id")
            and is_configured_fn(m["provider"])
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda m: float(m.get("quality_prior", 0.0)), reverse=True)
        return candidates[0]
