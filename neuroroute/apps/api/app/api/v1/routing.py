"""Routing Policy CRUD and activation endpoints."""
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from app.security.deps import (
    UserPrincipal,
    assert_org_role,
    assert_project_in_org,
    get_current_user,
)
from app.services.audit import record_audit_event

router = APIRouter(prefix="/routing-policies", tags=["Routing Policies"])

DEFAULT_POLICY_CONFIG: Dict[str, Any] = {
    "complexity_thresholds": {"small_max": 4.0, "medium_max": 7.0, "high_max": 9.0},
    "preferred_providers": ["local", "gemini", "openai", "anthropic"],
    "fallback_providers": ["local"],
    "weights": {"quality": 0.35, "latency": 0.25, "cost": 0.20, "task_compatibility": 0.10, "availability": 0.10},
    "rag_rule": "auto",  # auto | always | never
    "tool_rule": "auto",  # auto | always | never
    "verification_strictness": "standard",  # relaxed | standard | strict
    "escalation_threshold": 0.65,
    "max_escalations": 1,
    "max_retries": 2,
    "max_cost_usd": 0.25,
    "max_latency_ms": 15000.0,
    "max_tokens": 4096,
}


class RoutingPolicyCreate(BaseModel):
    organization_id: str
    project_id: str
    name: str = Field(..., min_length=2, max_length=120)
    mode: str = Field(default="automatic", regex="^(automatic|manual)$")
    config: Dict[str, Any] = Field(default_factory=lambda: dict(DEFAULT_POLICY_CONFIG))
    activate: bool = True


class RoutingPolicyUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    mode: Optional[str] = Field(default=None, regex="^(automatic|manual)$")
    config: Optional[Dict[str, Any]] = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_active_routing_policy(db: Any, project_id: str) -> Dict[str, Any]:
    row = db.fetch_one(
        """
        SELECT * FROM routing_policies
        WHERE project_id = ? AND is_active = 1
        ORDER BY updated_at DESC LIMIT 1
        """,
        (project_id,),
    )
    if not row:
        return {
            "id": None,
            "name": "Default Automatic Policy",
            "mode": "automatic",
            "config": dict(DEFAULT_POLICY_CONFIG),
        }
    row["config"] = json.loads(row.pop("config_json", "{}") or "{}")
    return row


@router.get("")
def list_routing_policies(
    request: Request,
    organization_id: str = Query(...),
    project_id: str = Query(...),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    assert_project_in_org(db, project_id, organization_id)
    rows = db.fetch_all(
        """
        SELECT * FROM routing_policies
        WHERE organization_id = ? AND project_id = ?
        ORDER BY is_active DESC, updated_at DESC
        """,
        (organization_id, project_id),
    )
    for r in rows:
        r["config"] = json.loads(r.pop("config_json", "{}") or "{}")
    return {"items": rows, "total": len(rows), "default_config": DEFAULT_POLICY_CONFIG}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_routing_policy(
    payload: RoutingPolicyCreate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, payload.organization_id, ("owner", "admin", "developer"))
    assert_project_in_org(db, payload.project_id, payload.organization_id)
    merged_cfg = {**DEFAULT_POLICY_CONFIG, **payload.config}
    policy_id = str(uuid.uuid4())
    now = _utc_now()

    with db.transaction() as conn:
        if payload.activate:
            conn.execute(
                "UPDATE routing_policies SET is_active = 0 WHERE project_id = ?",
                (payload.project_id,),
            )
        conn.execute(
            """
            INSERT INTO routing_policies (
                id, organization_id, project_id, name, mode, is_active, config_json, version, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                policy_id,
                payload.organization_id,
                payload.project_id,
                payload.name.strip(),
                payload.mode,
                1 if payload.activate else 0,
                json.dumps(merged_cfg),
                now,
                now,
            ),
        )
    record_audit_event(
        db,
        action="routing_policy.created",
        resource_type="routing_policy",
        resource_id=policy_id,
        organization_id=payload.organization_id,
        project_id=payload.project_id,
        actor_user_id=user.user_id,
    )
    row = db.fetch_one("SELECT * FROM routing_policies WHERE id = ?", (policy_id,))
    row["config"] = json.loads(row.pop("config_json", "{}") or "{}")
    return row


@router.patch("/{policy_id}")
def update_routing_policy(
    policy_id: str,
    payload: RoutingPolicyUpdate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    row = db.fetch_one("SELECT * FROM routing_policies WHERE id = ?", (policy_id,))
    if not row:
        raise HTTPException(status_code=404, detail="Routing policy not found.")
    assert_org_role(db, user.user_id, row["organization_id"], ("owner", "admin", "developer"))
    cur_cfg = json.loads(row.get("config_json") or "{}")
    new_cfg = {**cur_cfg, **(payload.config or {})}
    db.execute(
        """
        UPDATE routing_policies
        SET name = ?, mode = ?, config_json = ?, version = version + 1, updated_at = ?
        WHERE id = ?
        """,
        (
            payload.name.strip() if payload.name else row["name"],
            payload.mode or row["mode"],
            json.dumps(new_cfg),
            _utc_now(),
            policy_id,
        ),
    )
    updated = db.fetch_one("SELECT * FROM routing_policies WHERE id = ?", (policy_id,))
    updated["config"] = json.loads(updated.pop("config_json", "{}") or "{}")
    return updated


@router.post("/{policy_id}/activate")
def activate_routing_policy(
    policy_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    row = db.fetch_one("SELECT * FROM routing_policies WHERE id = ?", (policy_id,))
    if not row:
        raise HTTPException(status_code=404, detail="Routing policy not found.")
    assert_org_role(db, user.user_id, row["organization_id"], ("owner", "admin", "developer"))
    now = _utc_now()
    with db.transaction() as conn:
        conn.execute("UPDATE routing_policies SET is_active = 0 WHERE project_id = ?", (row["project_id"],))
        conn.execute("UPDATE routing_policies SET is_active = 1, updated_at = ? WHERE id = ?", (now, policy_id))
    return {"status": "activated", "id": policy_id}
