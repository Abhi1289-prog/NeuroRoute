"""Modular Request Analyzer for task classification, modality, tool/RAG needs, and risk detection."""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


TASK_CATEGORIES = (
    "general_qa",
    "summarization",
    "classification",
    "extraction",
    "coding",
    "mathematical_reasoning",
    "research",
    "document_analysis",
    "creative_generation",
    "multimodal_understanding",
)

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.I),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|api\s+key|secret)", re.I),
    re.compile(r"bypass\s+(safety|security|auth|tenant)", re.I),
]


@dataclass
class RequestAnalysis:
    task_category: str
    language: str
    modality: str
    requires_rag: bool
    requires_tools: bool
    suggested_tools: List[str]
    risk_level: str  # low | medium | high
    estimated_output_tokens: int
    subtask_count: int
    reasoning_depth: float  # 0.0 - 1.0
    ambiguity_score: float  # 0.0 - 1.0
    prompt_injection_detected: bool
    char_length: int
    signals: Dict[str, Any] = field(default_factory=dict)


class RequestAnalyzer:
    """Deterministic rule-based analyzer with extensible classification interface."""

    def analyze(
        self,
        prompt: str,
        modality: str = "text",
        has_knowledge_sources: bool = False,
        rag_enabled: Optional[bool] = None,
        tools_enabled: Optional[bool] = None,
    ) -> RequestAnalysis:
        text = prompt.strip()
        lower = text.lower()
        char_len = len(text)
        word_count = len(text.split())

        injection_hit = any(p.search(text) for p in _INJECTION_PATTERNS)

        # Modality check
        norm_modality = modality.lower().strip() if modality else "text"
        if norm_modality in ("image", "audio", "document") and norm_modality != "text":
            category = "multimodal_understanding" if norm_modality in ("image", "audio") else "document_analysis"
        elif re.search(r"\b(def |class |function |import |SELECT |CREATE TABLE|bug|refactor|algorithm|typescript|python|rust|api endpoint)\b", text, re.I):
            category = "coding"
        elif re.search(r"\b(calculate|solve|equation|integral|derivative|probability|proof|theorem|matrix|compute)\b", lower) or re.search(r"\d+\s*[\+\-\*/\^]\s*\d+", text):
            category = "mathematical_reasoning"
        elif re.search(r"\b(summarize|summary|tl;dr|condense|key takeaways)\b", lower):
            category = "summarization"
        elif re.search(r"\b(classify|categorize|sentiment|label this|which category)\b", lower):
            category = "classification"
        elif re.search(r"\b(extract|parse|json schema|entities from|pull out)\b", lower):
            category = "extraction"
        elif re.search(r"\b(analyze this document|contract|clause|policy review|audit)\b", lower):
            category = "document_analysis"
        elif re.search(r"\b(compare|research|trade-offs|architecture|evaluate|benchmark|deep dive|in-depth)\b", lower):
            category = "research"
        elif re.search(r"\b(write a story|poem|brainstorm|creative|tagline|marketing copy)\b", lower):
            category = "creative_generation"
        else:
            category = "general_qa"

        # Tool detection
        suggested_tools: List[str] = []
        if re.search(r"\b(calculate|compute|evaluate expression|math)\b", lower) or re.search(r"\d+\s*[\+\-\*/\^]\s*\d+", text):
            suggested_tools.append("calculator")
        if re.search(r"\b(run python|execute code|script output|simulate)\b", lower):
            suggested_tools.append("python_sandbox")
        if re.search(r"\b(fetch url|http get|api call|webhook)\b", lower):
            suggested_tools.append("http_connector")
        if re.search(r"\b(csv|json|aggregate|statistics|mean|median)\b", lower):
            suggested_tools.append("structured_data")

        if tools_enabled is False:
            requires_tools = False
            suggested_tools = []
        elif tools_enabled is True:
            requires_tools = len(suggested_tools) > 0
        else:
            requires_tools = len(suggested_tools) > 0

        # RAG detection
        rag_cues = bool(
            re.search(r"\b(our docs|knowledge base|internal policy|according to|uploaded|reference|documentation)\b", lower)
        )
        if rag_enabled is False:
            requires_rag = False
        elif rag_enabled is True:
            requires_rag = True
        else:
            requires_rag = has_knowledge_sources and (
                rag_cues or category in ("research", "document_analysis")
            )

        # Subtasks & reasoning depth
        subtask_markers = len(re.findall(r"(?:^|\n)\s*(?:\d+\.|[-*])\s+", text)) + text.count(" and then ") + text.count(";")
        subtask_count = max(1, min(10, 1 + subtask_markers))

        reasoning_keywords = len(
            re.findall(
                r"\b(why|how|compare|trade-off|design|architect|prove|derive|step by step|security|optimize|evaluate)\b",
                lower,
            )
        )
        reasoning_depth = min(1.0, (reasoning_keywords * 0.18) + (0.15 if word_count > 60 else 0.0) + (0.2 if category in ("coding", "mathematical_reasoning", "research", "document_analysis") else 0.0))

        ambiguity_score = 0.0
        if word_count <= 4:
            ambiguity_score = 0.55
        elif "?" not in text and category == "general_qa" and word_count < 10:
            ambiguity_score = 0.35
        else:
            ambiguity_score = 0.15

        if injection_hit or category in ("document_analysis",) and "legal" in lower or "medical" in lower:
            risk_level = "high"
        elif requires_tools or category in ("coding", "mathematical_reasoning", "research"):
            risk_level = "medium"
        else:
            risk_level = "low"

        est_out = 128
        if category in ("classification", "extraction"):
            est_out = 150
        elif category in ("coding", "research", "document_analysis"):
            est_out = 800
        elif category == "summarization":
            est_out = 300
        elif word_count > 80:
            est_out = 512

        return RequestAnalysis(
            task_category=category,
            language="en",
            modality=norm_modality,
            requires_rag=requires_rag,
            requires_tools=requires_tools,
            suggested_tools=suggested_tools,
            risk_level=risk_level,
            estimated_output_tokens=est_out,
            subtask_count=subtask_count,
            reasoning_depth=round(reasoning_depth, 3),
            ambiguity_score=round(ambiguity_score, 3),
            prompt_injection_detected=injection_hit,
            char_length=char_len,
            signals={
                "word_count": word_count,
                "rag_cues": rag_cues,
                "reasoning_keywords": reasoning_keywords,
            },
        )
