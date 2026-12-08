"""Authentication, RBAC, API key validation, and tenant isolation dependencies."""
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from fastapi import Depends, HTTPException, Request, status

from app.security.crypto import decode_access_token, hash_token

ROLE_RANK = {"viewer": 1, "developer": 2, "admin": 3, "owner": 4}


@dataclass
class UserPrincipal:
    user_id: str
    email: str
    full_name: str


@dataclass
class TenantPrincipal:
    organization_id: str
    project_id: str
    user_id: Optional[str] = None
    api_key_id: Optional[str] = None
    role: Optional[str] = None
    scopes: Optional[List[str]] = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_current_user(request: Request) -> UserPrincipal:
    auth_header = request.headers.get("Authorization", "")
    token = ""
    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
    elif "nr_access_token" in request.cookies:
        token = request.cookies.get("nr_access_token", "")

    if not token or token.startswith("nr_live_"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Valid user authentication token required.",
        )

    settings = request.app.state.settings
    payload = decode_access_token(token, settings.JWT_SECRET_KEY)
    if not payload or "sub" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
        )

    db = request.app.state.db
    user = db.fetch_one(
        "SELECT id, email, full_name, is_active FROM users WHERE id = ? AND deleted_at IS NULL",
        (payload["sub"],),
    )
    if not user or not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or inactive.",
        )
    return UserPrincipal(user_id=user["id"], email=user["email"], full_name=user["full_name"])


def assert_org_role(
    db: Any,
    user_id: str,
    organization_id: str,
    allowed_roles: Sequence[str] = ("viewer", "developer", "admin", "owner"),
) -> str:
    membership = db.fetch_one(
        """
        SELECT om.role
        FROM organization_members om
        JOIN organizations o ON o.id = om.organization_id
        WHERE om.user_id = ? AND om.organization_id = ? AND o.deleted_at IS NULL
        """,
        (user_id, organization_id),
    )
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this organization.",
        )
    role = membership["role"]
    if role not in allowed_roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{role}' is not authorized for this action.",
        )
    return role


def assert_project_in_org(db: Any, project_id: str, organization_id: str) -> Dict[str, Any]:
    proj = db.fetch_one(
        """
        SELECT * FROM projects
        WHERE id = ? AND organization_id = ? AND deleted_at IS NULL
        """,
        (project_id, organization_id),
    )
    if not proj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found in this organization.",
        )
    return proj


def get_inference_principal(request: Request) -> TenantPrincipal:
    """Authenticate inference requests via API key (nr_live_...) or JWT + project headers."""
    db = request.app.state.db
    cache = request.app.state.cache

    raw_api_key = request.headers.get("X-API-Key", "").strip()
    auth_header = request.headers.get("Authorization", "").strip()
    if not raw_api_key and auth_header.startswith("Bearer nr_live_"):
        raw_api_key = auth_header[7:].strip()

    if raw_api_key:
        if not raw_api_key.startswith("nr_live_"):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Malformed API key.",
            )
        key_hash = hash_token(raw_api_key)
        row = db.fetch_one(
            """
            SELECT ak.*, p.deleted_at AS proj_deleted, o.deleted_at AS org_deleted
            FROM api_keys ak
            JOIN projects p ON p.id = ak.project_id
            JOIN organizations o ON o.id = ak.organization_id
            WHERE ak.key_hash = ?
            """,
            (key_hash,),
        )
        if not row or row["revoked_at"] is not None or row["proj_deleted"] or row["org_deleted"]:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or revoked API key.",
            )

        allowed, remaining, reset_after = cache.check_rate_limit(
            f"apikey:{row['id']}", int(row["rate_limit_per_minute"]), 60
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"API key rate limit exceeded. Retry after {reset_after}s.",
                headers={"Retry-After": str(reset_after)},
            )

        db.execute(
            "UPDATE api_keys SET last_used_at = ?, updated_at = ? WHERE id = ?",
            (_utc_now(), _utc_now(), row["id"]),
        )
        import json
        scopes = json.loads(row["scopes_json"] or "[]")
        return TenantPrincipal(
            organization_id=row["organization_id"],
            project_id=row["project_id"],
            api_key_id=row["id"],
            scopes=scopes,
        )

    # Fallback: JWT session + X-Project-ID (and optional X-Organization-ID) for Dashboard Playground
    user = get_current_user(request)
    project_id = request.headers.get("X-Project-ID", "").strip()
    org_id = request.headers.get("X-Organization-ID", "").strip()
    if not project_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing API key or X-Project-ID header.",
        )
    proj = db.fetch_one(
        "SELECT id, organization_id FROM projects WHERE id = ? AND deleted_at IS NULL",
        (project_id,),
    )
    if not proj:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    if org_id and proj["organization_id"] != org_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-tenant project access denied.")
    role = assert_org_role(
        db, user.user_id, proj["organization_id"], ("developer", "admin", "owner")
    )
    return TenantPrincipal(
        organization_id=proj["organization_id"],
        project_id=proj["id"],
        user_id=user.user_id,
        role=role,
        scopes=["inference:write", "inference:read"],
    )
