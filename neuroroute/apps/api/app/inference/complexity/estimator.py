"""Hybrid Complexity Estimator (0-10 normalized score) with benchmark dataset."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.inference.analyzer.analyzer import RequestAnalysis


@dataclass
class ComplexityEstimate:
    score: float  # 0.0 to 10.0
    band: str  # small | medium | high | premium
    features: Dict[str, float]
    explanation: str


DEFAULT_THRESHOLDS = {
    "small_max": 4.0,
    "medium_max": 7.0,
    "high_max": 9.0,
}


class ComplexityEstimator:
    """
    Hybrid rule-weighted complexity estimator (0-10).
    Note: Uses deterministic feature weights rather than a trained neural classifier.
    """

    def estimate(
        self,
        analysis: RequestAnalysis,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> ComplexityEstimate:
        th = thresholds or DEFAULT_THRESHOLDS

        cat_base = {
            "classification": 1.2,
            "general_qa": 1.8,
            "summarization": 2.8,
            "extraction": 2.5,
            "creative_generation": 3.5,
            "coding": 5.5,
            "mathematical_reasoning": 6.0,
            "document_analysis": 6.2,
            "research": 6.8,
            "multimodal_understanding": 5.8,
        }.get(analysis.task_category, 2.5)

        length_factor = min(1.5, analysis.char_length / 800.0)
        subtask_factor = min(1.5, max(0, analysis.subtask_count - 1) * 0.45)
        reasoning_factor = analysis.reasoning_depth * 2.2
        rag_factor = 0.8 if analysis.requires_rag else 0.0
        tool_factor = 0.9 if analysis.requires_tools else 0.0
        multimodal_factor = 1.0 if analysis.modality != "text" else 0.0
        ambiguity_factor = analysis.ambiguity_score * 0.4

        raw_score = (
            cat_base
            + length_factor
            + subtask_factor
            + reasoning_factor
            + rag_factor
            + tool_factor
            + multimodal_factor
            + ambiguity_factor
        )
        score = round(max(0.0, min(10.0, raw_score)), 2)

        if score <= float(th.get("small_max", 4.0)):
            band = "small"
        elif score <= float(th.get("medium_max", 7.0)):
            band = "medium"
        elif score <= float(th.get("high_max", 9.0)):
            band = "high"
        else:
            band = "premium"

        features = {
            "category_base": round(cat_base, 2),
            "length_factor": round(length_factor, 2),
            "subtask_factor": round(subtask_factor, 2),
            "reasoning_factor": round(reasoning_factor, 2),
            "rag_factor": rag_factor,
            "tool_factor": tool_factor,
            "multimodal_factor": multimodal_factor,
        }
        explanation = (
            f"Score {score}/10 -> '{band}' band (category={analysis.task_category}, "
            f"subtasks={analysis.subtask_count}, rag={analysis.requires_rag}, tools={analysis.requires_tools})."
        )
        return ComplexityEstimate(score=score, band=band, features=features, explanation=explanation)


# Labeled evaluation dataset for deterministic estimator benchmarking
LABELED_COMPLEXITY_BENCHMARK: List[Dict[str, Any]] = [
    {"prompt": "What is the capital of France?", "expected_band": "small"},
    {"prompt": "Classify this review as positive or negative: Great service!", "expected_band": "small"},
    {"prompt": "Summarize this short paragraph about HTTP status codes.", "expected_band": "small"},
    {"prompt": "Write a Python function to parse CSV rows and validate email addresses with unit tests.", "expected_band": "medium"},
    {"prompt": "Calculate 145 * 28 + 900 / 3 and explain each step.", "expected_band": "medium"},
    {"prompt": "Compare microservices vs modular monolith trade-offs for a 10-person engineering team: 1. Latency 2. Deployment 3. Cost 4. Observability.", "expected_band": "high"},
    {"prompt": "Design a multi-region active-active PostgreSQL and Redis architecture with zero-downtime schema migrations, circuit breakers, and security audit controls: 1. Replication 2. Failover 3. Security 4. Cost.", "expected_band": "high"},
]
