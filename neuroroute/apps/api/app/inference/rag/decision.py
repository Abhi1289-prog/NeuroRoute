"""Automatic RAG Decision Engine based on user prompts and project knowledge."""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.inference.analyzer.analyzer import RequestAnalysis
from app.inference.rag.service import RagService

_EXPLICIT_RAG_CUES = re.compile(
    r"\b(our docs|knowledge base|internal policy|according to|uploaded|reference|documentation|runbook|handbook|policy|project)\b",
    re.I,
)


@dataclass
class RagDecision:
    should_use_rag: bool
    mode: str  # explicit_on | explicit_off | policy_always | policy_never | auto_semantic | auto_cue | auto_skipped
    reason: str
    confidence: float
    best_match_score: float = 0.0
    candidate_chunks: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "used": self.should_use_rag,
            "mode": self.mode,
            "reason": self.reason,
            "confidence": self.confidence,
            "best_match_score": self.best_match_score,
            "matched_sources": [
                {
                    "filename": c["filename"],
                    "chunk_index": c["chunk_index"],
                    "score": c["score"],
                }
                for c in self.candidate_chunks
            ],
        }


class RagDecisionEngine:
    """Dynamically decides whether RAG retrieval is needed for a request."""

    def decide(
        self,
        rag_service: RagService,
        organization_id: str,
        project_id: str,
        prompt: str,
        analysis: RequestAnalysis,
        rag_enabled: Optional[bool] = None,
        policy_rag_rule: str = "auto",
        semantic_threshold: float = 0.16,
    ) -> RagDecision:
        has_kb = rag_service.has_knowledge_sources(organization_id, project_id)

        if rag_enabled is False:
            return RagDecision(
                should_use_rag=False,
                mode="explicit_off",
                reason="RAG explicitly disabled in request.",
                confidence=1.0,
            )

        if policy_rag_rule == "never" and rag_enabled is not True:
            return RagDecision(
                should_use_rag=False,
                mode="policy_never",
                reason="Active routing policy disables RAG.",
                confidence=1.0,
            )

        if not has_kb:
            return RagDecision(
                should_use_rag=False,
                mode="auto_skipped",
                reason="No indexed knowledge documents exist in this project.",
                confidence=1.0,
            )

        # Probe project knowledge base for semantic/lexical relevance
        probe_chunks = rag_service.retrieve(
            organization_id=organization_id,
            project_id=project_id,
            query=prompt,
            top_k=3,
            min_score=0.05,
        )
        best_score = max((float(c["score"]) for c in probe_chunks), default=0.0)

        if rag_enabled is True:
            return RagDecision(
                should_use_rag=True,
                mode="explicit_on",
                reason=f"RAG explicitly enabled by request ({len(probe_chunks)} relevant chunks found).",
                confidence=1.0,
                best_match_score=best_score,
                candidate_chunks=probe_chunks,
            )

        if policy_rag_rule == "always":
            return RagDecision(
                should_use_rag=True,
                mode="policy_always",
                reason=f"Active routing policy enforces RAG ({len(probe_chunks)} relevant chunks found).",
                confidence=1.0,
                best_match_score=best_score,
                candidate_chunks=probe_chunks,
            )

        # Automatic mode: check both semantic/lexical match and prompt cues
        has_cue = bool(_EXPLICIT_RAG_CUES.search(prompt))
        if best_score >= semantic_threshold:
            return RagDecision(
                should_use_rag=True,
                mode="auto_semantic",
                reason=f"Automatically enabled RAG: prompt matched project knowledge (top score {best_score:.2f}).",
                confidence=round(min(0.99, 0.55 + best_score), 3),
                best_match_score=best_score,
                candidate_chunks=probe_chunks,
            )

        if has_cue and probe_chunks:
            return RagDecision(
                should_use_rag=True,
                mode="auto_cue",
                reason=f"Automatically enabled RAG based on documentation/policy cue (top score {best_score:.2f}).",
                confidence=0.78,
                best_match_score=best_score,
                candidate_chunks=probe_chunks,
            )

        if analysis.task_category in ("document_analysis", "research") and probe_chunks:
            return RagDecision(
                should_use_rag=True,
                mode="auto_cue",
                reason=f"Automatically enabled RAG for {analysis.task_category} task with matching project knowledge.",
                confidence=0.72,
                best_match_score=best_score,
                candidate_chunks=probe_chunks,
            )

        return RagDecision(
            should_use_rag=False,
            mode="auto_skipped",
            reason=f"Prompt did not require project knowledge (top match score {best_score:.2f} < {semantic_threshold:.2f}).",
            confidence=0.85,
            best_match_score=best_score,
        )
