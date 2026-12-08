"""Independent Verification and Quality Evaluation component."""
from typing import Any, Dict, List, Optional


class QualityEvaluator:
    """
    Evaluates inference outputs using evidence support, tool validation,
    consistency, and completeness without blindly trusting model confidence.
    Missing/inapplicable signals remain None and are excluded from averaging.
    """

    def evaluate(
        self,
        prompt: str,
        output_text: str,
        rag_chunks: Optional[List[Dict[str, Any]]] = None,
        tool_results: Optional[List[Dict[str, Any]]] = None,
        strictness: str = "standard",
        risk_level: str = "low",
        threshold: float = 0.65,
    ) -> Dict[str, Any]:
        text = (output_text or "").strip()
        if not text:
            return {
                "evidence_support": None,
                "verification_score": 0.0,
                "tool_validation": None,
                "consistency_score": 0.0,
                "completeness_score": 0.0,
                "overall_score": 0.0,
                "passed": False,
                "strictness": strictness,
                "notes": "Empty model output.",
            }

        # Evidence support (only when RAG chunks were retrieved)
        evidence_support: Optional[float] = None
        if rag_chunks:
            out_words = set(text.lower().split())
            chunk_words = set(" ".join(c.get("content", "") for c in rag_chunks).lower().split())
            overlap = len(out_words & chunk_words) / max(1, min(len(out_words), 40))
            evidence_support = round(min(1.0, 0.45 + overlap * 0.55), 3)

        # Tool validation (only when tools actually ran)
        tool_validation: Optional[float] = None
        if tool_results:
            ran = [t for t in tool_results if t.get("status") in ("completed", "failed")]
            if ran:
                ok_count = sum(1 for t in ran if t.get("status") == "completed")
                tool_validation = round(ok_count / len(ran), 3)

        # Consistency & completeness
        completeness = 0.85 if len(text.split()) >= 8 else 0.60
        if "error" in text.lower() and "failed" in text.lower():
            consistency = 0.45
        else:
            consistency = 0.88

        # Independent structural verification score
        verification_score = round((completeness * 0.5 + consistency * 0.5), 3)

        signals = [
            s
            for s in (evidence_support, verification_score, tool_validation, consistency, completeness)
            if s is not None
        ]
        overall = round(sum(signals) / max(1, len(signals)), 3)

        effective_threshold = threshold
        if strictness == "strict" or risk_level == "high":
            effective_threshold = max(threshold, 0.78)
        elif strictness == "relaxed":
            effective_threshold = min(threshold, 0.55)

        passed = overall >= effective_threshold
        if tool_validation is not None and tool_validation < 0.5 and risk_level != "low":
            passed = False

        notes = (
            f"overall={overall} vs threshold={effective_threshold} "
            f"(strictness={strictness}, risk={risk_level})"
        )
        return {
            "evidence_support": evidence_support,
            "verification_score": verification_score,
            "tool_validation": tool_validation,
            "consistency_score": consistency,
            "completeness_score": completeness,
            "overall_score": overall,
            "passed": passed,
            "strictness": strictness,
            "notes": notes,
        }
