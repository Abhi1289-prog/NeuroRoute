"""Model Registry and Provider Connection API endpoints."""
import json
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from app.inference.registry.service import ModelRegistryService
from app.security.crypto import encrypt_secret
from app.security.deps import UserPrincipal, assert_org_role, get_current_user
from app.services.audit import record_audit_event

router = APIRouter(tags=["Models & Providers"])


class ModelCreateRequest(BaseModel):
    organization_id: str
    provider: str
    model_identifier: str
    display_name: str
    category: str = Field(..., regex="^(small|medium|high|premium)$")
    context_window: int = Field(default=8192, ge=512)
    input_cost_per_1k: float = Field(default=0.0, ge=0.0)
    output_cost_per_1k: float = Field(default=0.0, ge=0.0)
    estimated_latency_ms: float = Field(default=500.0, ge=1.0)
    quality_prior: float = Field(default=0.8, ge=0.0, le=1.0)
    capabilities: List[str] = Field(default_factory=lambda: ["text", "qa"])
    modalities: List[str] = Field(default_factory=lambda: ["text"])


class ModelUpdateRequest(BaseModel):
    display_name: Optional[str] = None
    category: Optional[str] = Field(default=None, regex="^(small|medium|high|premium)$")
    is_enabled: Optional[bool] = None
    input_cost_per_1k: Optional[float] = Field(default=None, ge=0.0)
    output_cost_per_1k: Optional[float] = Field(default=None, ge=0.0)
    estimated_latency_ms: Optional[float] = Field(default=None, ge=1.0)
    quality_prior: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    capabilities: Optional[List[str]] = None
    modalities: Optional[List[str]] = None


class ProviderConnectionCreate(BaseModel):
    organization_id: str
    provider: str = Field(..., regex="^(openai|gemini|anthropic|groq|openrouter|ollama|huggingface|local)$")
    display_name: str = Field(..., min_length=2, max_length=100)
    api_key: str = ""
    base_url: str = ""
    is_enabled: bool = True


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@router.get("/models")
def list_models(
    request: Request,
    organization_id: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    if organization_id:
        assert_org_role(db, user.user_id, organization_id)
    svc = ModelRegistryService(db, request.app.state.settings, request.app.state.circuit_breaker)
    items = svc.list_models(organization_id=organization_id, category=category)
    return {"items": items, "total": len(items)}


@router.post("/models", status_code=status.HTTP_201_CREATED)
def create_model(
    payload: ModelCreateRequest,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, payload.organization_id, ("owner", "admin", "developer"))
    model_id = str(uuid.uuid4())
    now = _utc_now()
    meta = {"capabilities": payload.capabilities, "modalities": payload.modalities}
    db.execute(
        """
        INSERT INTO models (
            id, organization_id, provider, model_identifier, display_name, category,
            context_window, input_cost_per_1k, output_cost_per_1k, estimated_latency_ms,
            quality_prior, is_enabled, health_status, metadata_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'healthy', ?, ?, ?)
        """,
        (
            model_id,
            payload.organization_id,
            payload.provider.lower(),
            payload.model_identifier,
            payload.display_name,
            payload.category,
            payload.context_window,
            payload.input_cost_per_1k,
            payload.output_cost_per_1k,
            payload.estimated_latency_ms,
            payload.quality_prior,
            json.dumps(meta),
            now,
            now,
        ),
    )
    record_audit_event(
        db,
        action="model.created",
        resource_type="model",
        resource_id=model_id,
        organization_id=payload.organization_id,
        actor_user_id=user.user_id,
    )
    row = db.fetch_one("SELECT * FROM models WHERE id = ?", (model_id,))
    row["capabilities"] = payload.capabilities
    row["modalities"] = payload.modalities
    return row


@router.patch("/models/{model_id}")
def update_model(
    model_id: str,
    payload: ModelUpdateRequest,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    row = db.fetch_one("SELECT * FROM models WHERE id = ?", (model_id,))
    if not row:
        raise HTTPException(status_code=404, detail="Model not found.")
    if row["organization_id"]:
        assert_org_role(db, user.user_id, row["organization_id"], ("owner", "admin", "developer"))

    meta = json.loads(row.get("metadata_json") or "{}")
    if payload.capabilities is not None:
        meta["capabilities"] = payload.capabilities
    if payload.modalities is not None:
        meta["modalities"] = payload.modalities

    db.execute(
        """
        UPDATE models SET
            display_name = ?, category = ?, is_enabled = ?,
            input_cost_per_1k = ?, output_cost_per_1k = ?,
            estimated_latency_ms = ?, quality_prior = ?,
            metadata_json = ?, updated_at = ?
        WHERE id = ?
        """,
        (
            payload.display_name if payload.display_name is not None else row["display_name"],
            payload.category if payload.category is not None else row["category"],
            (1 if payload.is_enabled else 0) if payload.is_enabled is not None else row["is_enabled"],
            payload.input_cost_per_1k if payload.input_cost_per_1k is not None else row["input_cost_per_1k"],
            payload.output_cost_per_1k if payload.output_cost_per_1k is not None else row["output_cost_per_1k"],
            payload.estimated_latency_ms if payload.estimated_latency_ms is not None else row["estimated_latency_ms"],
            payload.quality_prior if payload.quality_prior is not None else row["quality_prior"],
            json.dumps(meta),
            _utc_now(),
            model_id,
        ),
    )
    updated = db.fetch_one("SELECT * FROM models WHERE id = ?", (model_id,))
    updated["capabilities"] = meta.get("capabilities", [])
    updated["modalities"] = meta.get("modalities", ["text"])
    return updated


@router.delete("/models/{model_id}")
def delete_model(
    model_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    row = db.fetch_one("SELECT * FROM models WHERE id = ?", (model_id,))
    if not row:
        raise HTTPException(status_code=404, detail="Model not found.")
    if not row["organization_id"]:
        raise HTTPException(status_code=403, detail="Global catalog models cannot be deleted; disable instead.")
    assert_org_role(db, user.user_id, row["organization_id"], ("owner", "admin"))
    db.execute("DELETE FROM models WHERE id = ?", (model_id,))
    return {"status": "deleted", "id": model_id}


@router.post("/models/{model_id}/health-check")
async def health_check_model(
    model_id: str,
    request: Request,
    organization_id: str = Query(...),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    row = db.fetch_one("SELECT * FROM models WHERE id = ?", (model_id,))
    if not row:
        raise HTTPException(status_code=404, detail="Model not found.")
    svc = ModelRegistryService(db, request.app.state.settings, request.app.state.circuit_breaker)
    return await svc.health_check_model(organization_id, row)


@router.get("/providers/connections")
def list_provider_connections(
    request: Request,
    organization_id: str = Query(...),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    rows = db.fetch_all(
        """
        SELECT id, organization_id, provider, display_name, base_url, is_enabled,
               health_status, last_checked_at, created_at, updated_at,
               CASE WHEN encrypted_credentials != '' THEN 1 ELSE 0 END AS has_credentials
        FROM provider_connections
        WHERE organization_id = ?
        ORDER BY provider ASC
        """,
        (organization_id,),
    )
    return {"items": rows, "total": len(rows)}


@router.post("/providers/connections", status_code=status.HTTP_201_CREATED)
def upsert_provider_connection(
    payload: ProviderConnectionCreate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    settings = request.app.state.settings
    assert_org_role(db, user.user_id, payload.organization_id, ("owner", "admin"))
    now = _utc_now()
    enc = encrypt_secret(payload.api_key, settings.CREDENTIALS_MASTER_KEY) if payload.api_key else ""
    conn_id = str(uuid.uuid4())
    db.execute(
        """
        INSERT INTO provider_connections (
            id, organization_id, provider, display_name, encrypted_credentials, base_url,
            is_enabled, health_status, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'configured', ?, ?)
        ON CONFLICT(organization_id, provider, display_name) DO UPDATE SET
            encrypted_credentials = CASE WHEN excluded.encrypted_credentials != '' THEN excluded.encrypted_credentials ELSE provider_connections.encrypted_credentials END,
            base_url = excluded.base_url,
            is_enabled = excluded.is_enabled,
            updated_at = excluded.updated_at
        """,
        (
            conn_id,
            payload.organization_id,
            payload.provider.lower(),
            payload.display_name.strip(),
            enc,
            payload.base_url,
            1 if payload.is_enabled else 0,
            now,
            now,
        ),
    )
    record_audit_event(
        db,
        action="provider_connection.upserted",
        resource_type="provider_connection",
        resource_id=payload.provider.lower(),
        organization_id=payload.organization_id,
        actor_user_id=user.user_id,
    )
    return {
        "organization_id": payload.organization_id,
        "provider": payload.provider.lower(),
        "display_name": payload.display_name.strip(),
        "has_credentials": bool(enc),
        "is_enabled": payload.is_enabled,
    }
