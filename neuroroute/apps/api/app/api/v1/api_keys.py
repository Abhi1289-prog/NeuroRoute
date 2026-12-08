"""API Key management endpoints (hashed secrets, show-once, rotation, revocation, real connection test)."""
import json
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel

from app.schemas.auth import ApiKeyCreate
from app.security.crypto import generate_api_key, hash_token
from app.security.deps import (
    UserPrincipal,
    assert_org_role,
    assert_project_in_org,
    get_current_user,
)
from app.services.audit import record_audit_event

router = APIRouter(prefix="/api-keys", tags=["API Keys"])


class ApiKeyTestRequest(BaseModel):
    api_key: str
    project_id: Optional[str] = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@router.get("")
def list_api_keys(
    request: Request,
    organization_id: str = Query(...),
    project_id: Optional[str] = Query(default=None),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    if project_id:
        assert_project_in_org(db, project_id, organization_id)
        rows = db.fetch_all(
            """
            SELECT ak.id, ak.organization_id, ak.project_id, p.name AS project_name,
                   ak.name, ak.key_prefix, ak.scopes_json,
                   ak.rate_limit_per_minute, ak.last_used_at, ak.revoked_at, ak.created_at, ak.updated_at
            FROM api_keys ak
            JOIN projects p ON p.id = ak.project_id
            WHERE ak.organization_id = ? AND ak.project_id = ?
            ORDER BY ak.created_at DESC
            """,
            (organization_id, project_id),
        )
    else:
        rows = db.fetch_all(
            """
            SELECT ak.id, ak.organization_id, ak.project_id, p.name AS project_name,
                   ak.name, ak.key_prefix, ak.scopes_json,
                   ak.rate_limit_per_minute, ak.last_used_at, ak.revoked_at, ak.created_at, ak.updated_at
            FROM api_keys ak
            JOIN projects p ON p.id = ak.project_id
            WHERE ak.organization_id = ?
            ORDER BY ak.created_at DESC
            """,
            (organization_id,),
        )
    for r in rows:
        r["scopes"] = json.loads(r.pop("scopes_json", "[]"))
    return {"items": rows, "total": len(rows)}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_api_key(
    payload: ApiKeyCreate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, payload.organization_id, ("owner", "admin", "developer"))
    proj = assert_project_in_org(db, payload.project_id, payload.organization_id)

    raw_key, key_prefix, key_hash = generate_api_key()
    key_id = str(uuid.uuid4())
    now = _utc_now()
    db.execute(
        """
        INSERT INTO api_keys (
            id, organization_id, project_id, created_by, name, key_prefix, key_hash,
            scopes_json, rate_limit_per_minute, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            key_id,
            payload.organization_id,
            payload.project_id,
            user.user_id,
            payload.name.strip(),
            key_prefix,
            key_hash,
            json.dumps(payload.scopes),
            payload.rate_limit_per_minute,
            now,
            now,
        ),
    )
    record_audit_event(
        db,
        action="api_key.created",
        resource_type="api_key",
        resource_id=key_id,
        organization_id=payload.organization_id,
        project_id=payload.project_id,
        actor_user_id=user.user_id,
        details={"key_prefix": key_prefix},
    )
    return {
        "id": key_id,
        "organization_id": payload.organization_id,
        "project_id": payload.project_id,
        "project_name": proj["name"],
        "name": payload.name.strip(),
        "key_prefix": key_prefix,
        "secret_key": raw_key,  # Shown only once on creation
        "scopes": payload.scopes,
        "rate_limit_per_minute": payload.rate_limit_per_minute,
        "created_at": now,
    }


@router.post("/test")
def test_api_key_connection(
    payload: ApiKeyTestRequest,
    request: Request,
):
    """
    Validate a NeuroRoute API key through the real key-lookup, tenant, and rate-limit pipeline.
    Never logs or stores the submitted secret. Validates NeuroRoute auth (not upstream LLM providers).
    """
    raw = (payload.api_key or "").strip()
    if not raw or not raw.startswith("nr_live_"):
        return {
            "success": False,
            "status": "invalid",
            "message": "The API key is malformed or invalid.",
        }

    db = request.app.state.db
    cache = request.app.state.cache
    key_hash = hash_token(raw)

    row = db.fetch_one(
        """
        SELECT ak.*, p.name AS project_name, p.deleted_at AS proj_deleted,
               o.name AS organization_name, o.deleted_at AS org_deleted
        FROM api_keys ak
        JOIN projects p ON p.id = ak.project_id
        JOIN organizations o ON o.id = ak.organization_id
        WHERE ak.key_hash = ?
        """,
        (key_hash,),
    )
    if not row:
        return {
            "success": False,
            "status": "invalid",
            "message": "The API key is invalid or does not exist.",
        }
    if row["revoked_at"] is not None:
        return {
            "success": False,
            "status": "revoked",
            "message": "This API key has been revoked.",
        }
    if row["proj_deleted"] or row["org_deleted"]:
        return {
            "success": False,
            "status": "unauthorized",
            "message": "The associated organization or project is no longer accessible.",
        }
    if payload.project_id and row["project_id"] != payload.project_id:
        return {
            "success": False,
            "status": "unauthorized",
            "message": "This API key does not belong to the selected project.",
        }

    allowed, remaining, reset_after = cache.check_rate_limit(
        f"apikey:{row['id']}", int(row["rate_limit_per_minute"]), 60
    )
    if not allowed:
        return {
            "success": False,
            "status": "rate_limited",
            "message": f"Rate limit exceeded for this API key. Retry after {reset_after}s.",
        }

    db.execute(
        "UPDATE api_keys SET last_used_at = ?, updated_at = ? WHERE id = ?",
        (_utc_now(), _utc_now(), row["id"]),
    )
    return {
        "success": True,
        "status": "valid",
        "message": "API key authenticated successfully.",
        "project": row["project_name"],
        "project_id": row["project_id"],
        "organization": row["organization_name"],
        "key_prefix": row["key_prefix"],
        "rate_limit_remaining": remaining,
    }


@router.delete("/{key_id}")
def revoke_api_key(
    key_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    row = db.fetch_one("SELECT * FROM api_keys WHERE id = ?", (key_id,))
    if not row:
        raise HTTPException(status_code=404, detail="API key not found.")
    assert_org_role(db, user.user_id, row["organization_id"], ("owner", "admin", "developer"))
    now = _utc_now()
    db.execute(
        "UPDATE api_keys SET revoked_at = ?, updated_at = ? WHERE id = ?",
        (now, now, key_id),
    )
    record_audit_event(
        db,
        action="api_key.revoked",
        resource_type="api_key",
        resource_id=key_id,
        organization_id=row["organization_id"],
        project_id=row["project_id"],
        actor_user_id=user.user_id,
    )
    return {"status": "revoked", "id": key_id}


@router.post("/{key_id}/rotate")
def rotate_api_key(
    key_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    row = db.fetch_one("SELECT * FROM api_keys WHERE id = ?", (key_id,))
    if not row:
        raise HTTPException(status_code=404, detail="API key not found.")
    assert_org_role(db, user.user_id, row["organization_id"], ("owner", "admin", "developer"))

    raw_key, key_prefix, key_hash = generate_api_key()
    new_id = str(uuid.uuid4())
    now = _utc_now()
    with db.transaction() as conn:
        conn.execute(
            "UPDATE api_keys SET revoked_at = ?, updated_at = ? WHERE id = ?",
            (now, now, key_id),
        )
        conn.execute(
            """
            INSERT INTO api_keys (
                id, organization_id, project_id, created_by, name, key_prefix, key_hash,
                scopes_json, rate_limit_per_minute, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id,
                row["organization_id"],
                row["project_id"],
                user.user_id,
                row["name"],
                key_prefix,
                key_hash,
                row["scopes_json"],
                row["rate_limit_per_minute"],
                now,
                now,
            ),
        )
    record_audit_event(
        db,
        action="api_key.rotated",
        resource_type="api_key",
        resource_id=new_id,
        organization_id=row["organization_id"],
        project_id=row["project_id"],
        actor_user_id=user.user_id,
        details={"previous_key_id": key_id},
    )
    return {
        "id": new_id,
        "rotated_from_id": key_id,
        "organization_id": row["organization_id"],
        "project_id": row["project_id"],
        "name": row["name"],
        "key_prefix": key_prefix,
        "secret_key": raw_key,
        "scopes": json.loads(row["scopes_json"] or "[]"),
        "rate_limit_per_minute": row["rate_limit_per_minute"],
        "created_at": now,
    }
