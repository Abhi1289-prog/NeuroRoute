"""Model Registry, Model Pool Manager, credential resolution, and fallback execution."""
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.inference.providers.adapters import build_provider_adapter
from app.inference.providers.base import (
    CircuitBreaker,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
)
from app.security.crypto import decrypt_secret

DEFAULT_CATALOG = [
    # Small tier
    ("local", "neuroroute-small-local", "NeuroRoute Small (Local)", "small", 16384, 0.0001, 0.0002, 40.0, 0.72, ["text", "classification", "summarization", "extraction", "qa"], ["text"]),
    ("openai", "gpt-4o-mini", "GPT-4o Mini", "small", 128000, 0.00015, 0.0006, 320.0, 0.80, ["text", "qa", "summarization", "classification", "extraction", "coding", "tools"], ["text", "image"]),
    ("gemini", "gemini-2.0-flash-lite", "Gemini 2.0 Flash-Lite", "small", 1000000, 0.000075, 0.0003, 250.0, 0.78, ["text", "qa", "summarization", "classification", "extraction"], ["text", "image"]),
    ("groq", "llama-3.1-8b-instant", "Llama 3.1 8B (Groq)", "small", 131072, 0.00005, 0.00008, 120.0, 0.75, ["text", "qa", "classification", "summarization"], ["text"]),
    # Medium tier
    ("local", "neuroroute-medium-local", "NeuroRoute Medium (Local)", "medium", 32768, 0.0004, 0.0008, 90.0, 0.82, ["text", "qa", "summarization", "coding", "extraction", "rag", "tools"], ["text", "document"]),
    ("gemini", "gemini-2.0-flash", "Gemini 2.0 Flash", "medium", 1000000, 0.0001, 0.0004, 380.0, 0.87, ["text", "qa", "coding", "research", "rag", "tools", "multimodal"], ["text", "image", "audio", "document"]),
    ("anthropic", "claude-3-5-haiku-latest", "Claude 3.5 Haiku", "medium", 200000, 0.0008, 0.004, 420.0, 0.86, ["text", "qa", "coding", "summarization", "extraction", "tools"], ["text", "image"]),
    # High tier
    ("local", "neuroroute-high-local", "NeuroRoute High (Local)", "high", 65536, 0.0012, 0.0024, 150.0, 0.90, ["text", "coding", "math", "research", "document_analysis", "rag", "tools", "verification"], ["text", "image", "document"]),
    ("openai", "gpt-4o", "GPT-4o", "high", 128000, 0.0025, 0.01, 650.0, 0.93, ["text", "coding", "math", "research", "rag", "tools", "multimodal"], ["text", "image"]),
    ("anthropic", "claude-3-7-sonnet-latest", "Claude 3.7 Sonnet", "high", 200000, 0.003, 0.015, 720.0, 0.95, ["text", "coding", "math", "research", "document_analysis", "tools"], ["text", "image", "document"]),
    # Premium tier
    ("local", "neuroroute-premium-local", "NeuroRoute Premium (Local)", "premium", 128000, 0.003, 0.006, 220.0, 0.95, ["text", "coding", "math", "research", "document_analysis", "creative", "rag", "tools", "verification"], ["text", "image", "document"]),
    ("gemini", "gemini-2.5-pro", "Gemini 2.5 Pro", "premium", 1000000, 0.00125, 0.01, 950.0, 0.97, ["text", "coding", "math", "research", "document_analysis", "rag", "tools", "multimodal"], ["text", "image", "audio", "document"]),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def seed_default_models(db: Any) -> int:
    existing = db.fetch_one("SELECT COUNT(*) AS cnt FROM models")
    if existing and int(existing["cnt"]) > 0:
        return 0
    now = _utc_now()
    count = 0
    with db.transaction() as conn:
        for (
            provider,
            model_identifier,
            display_name,
            category,
            ctx,
            in_cost,
            out_cost,
            lat_ms,
            qual,
            caps,
            modalities,
        ) in DEFAULT_CATALOG:
            model_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO models (
                    id, organization_id, provider, model_identifier, display_name, category,
                    context_window, input_cost_per_1k, output_cost_per_1k, estimated_latency_ms,
                    quality_prior, is_enabled, health_status, metadata_json, created_at, updated_at
                ) VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'healthy', ?, ?, ?)
                """,
                (
                    model_id,
                    provider,
                    model_identifier,
                    display_name,
                    category,
                    ctx,
                    in_cost,
                    out_cost,
                    lat_ms,
                    qual,
                    json.dumps({"capabilities": caps, "modalities": modalities}),
                    now,
                    now,
                ),
            )
            for cap in caps:
                for mod in modalities:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO model_capabilities (id, model_id, capability, modality, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (str(uuid.uuid4()), model_id, cap, mod, now),
                    )
            count += 1
    return count


class ModelRegistryService:
    def __init__(self, db: Any, settings: Any, circuit_breaker: CircuitBreaker) -> None:
        self.db = db
        self.settings = settings
        self.circuit_breaker = circuit_breaker

    def list_models(
        self,
        organization_id: Optional[str] = None,
        category: Optional[str] = None,
        enabled_only: bool = False,
    ) -> List[Dict[str, Any]]:
        clauses = ["(organization_id IS NULL OR organization_id = ?)"]
        params: List[Any] = [organization_id or ""]
        if category:
            clauses.append("category = ?")
            params.append(category)
        if enabled_only:
            clauses.append("is_enabled = 1")
        sql = f"SELECT * FROM models WHERE {' AND '.join(clauses)} ORDER BY category, quality_prior DESC"
        rows = self.db.fetch_all(sql, tuple(params))
        for r in rows:
            meta = json.loads(r.pop("metadata_json", "{}") or "{}")
            r["capabilities"] = meta.get("capabilities", [])
            r["modalities"] = meta.get("modalities", ["text"])
            r["circuit_state"] = self.circuit_breaker.status(f"{r['provider']}:{r['model_identifier']}")
        return rows

    def get_pools(self, organization_id: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
        pools: Dict[str, List[Dict[str, Any]]] = {"small": [], "medium": [], "high": [], "premium": []}
        for m in self.list_models(organization_id=organization_id, enabled_only=True):
            pools.setdefault(m["category"], []).append(m)
        return pools

    def resolve_provider_credentials(self, organization_id: str, provider: str) -> Tuple[str, str]:
        """Return (api_key, base_url) from encrypted org connection or environment fallback."""
        p = provider.lower()
        if p == "local":
            return "", ""
        conn_row = self.db.fetch_one(
            """
            SELECT encrypted_credentials, base_url
            FROM provider_connections
            WHERE organization_id = ? AND provider = ? AND is_enabled = 1
            ORDER BY updated_at DESC LIMIT 1
            """,
            (organization_id, p),
        )
        if conn_row:
            api_key = decrypt_secret(
                conn_row.get("encrypted_credentials", ""),
                self.settings.CREDENTIALS_MASTER_KEY,
            )
            return api_key, conn_row.get("base_url", "") or ""

        env_map = {
            "openai": (self.settings.OPENAI_API_KEY, ""),
            "gemini": (self.settings.GEMINI_API_KEY, ""),
            "anthropic": (self.settings.ANTHROPIC_API_KEY, ""),
            "groq": (self.settings.GROQ_API_KEY, ""),
            "openrouter": (self.settings.OPENROUTER_API_KEY, ""),
            "ollama": ("", self.settings.OLLAMA_BASE_URL),
            "huggingface": (self.settings.HUGGINGFACE_API_KEY, ""),
        }
        return env_map.get(p, ("", ""))

    def is_provider_configured(self, organization_id: str, provider: str) -> bool:
        if provider == "local":
            return True
        api_key, base_url = self.resolve_provider_credentials(organization_id, provider)
        if provider == "ollama":
            return bool(base_url)
        return bool(api_key)

    async def health_check_model(self, organization_id: str, model_row: Dict[str, Any]) -> Dict[str, Any]:
        api_key, base_url = self.resolve_provider_credentials(organization_id, model_row["provider"])
        adapter = build_provider_adapter(model_row["provider"], api_key=api_key, base_url=base_url)
        result = await adapter.health_check(model_row["model_identifier"])
        new_status = result.get("status", "unknown")
        self.db.execute(
            "UPDATE models SET health_status = ?, updated_at = ? WHERE id = ?",
            (new_status, _utc_now(), model_row["id"]),
        )
        result["model_id"] = model_row["id"]
        return result

    async def execute_with_fallback(
        self,
        organization_id: str,
        candidates: List[Dict[str, Any]],
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.2,
        timeout_seconds: float = 30.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[ProviderResponse, Dict[str, Any], List[str]]:
        """Try ranked candidates in order with circuit breaker and fallback tracking."""
        errors: List[str] = []
        for model in candidates:
            cb_key = f"{model['provider']}:{model['model_identifier']}"
            if not self.circuit_breaker.allow_request(cb_key):
                errors.append(f"{cb_key}: circuit_open")
                continue

            api_key, base_url = self.resolve_provider_credentials(organization_id, model["provider"])
            if model["provider"] not in ("local", "ollama") and not api_key:
                errors.append(f"{cb_key}: credentials_not_configured")
                continue

            adapter = build_provider_adapter(model["provider"], api_key=api_key, base_url=base_url)
            req_meta = dict(metadata or {})
            req_meta["input_cost_per_1k"] = model["input_cost_per_1k"]
            req_meta["output_cost_per_1k"] = model["output_cost_per_1k"]
            req = ProviderRequest(
                prompt=prompt,
                model_identifier=model["model_identifier"],
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                metadata=req_meta,
            )
            try:
                resp = await adapter.generate(req)
                self.circuit_breaker.record_success(cb_key)
                return resp, model, errors
            except ProviderError as exc:
                self.circuit_breaker.record_failure(cb_key)
                errors.append(f"{cb_key}: {exc.message}")
                continue

        raise ProviderError("registry", f"All candidate models failed or unconfigured: {'; '.join(errors)}", retryable=False)
