"""Organization and team membership management endpoints."""
import re
import secrets
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.schemas.auth import (
    MemberInviteRequest,
    MemberRoleUpdate,
    OrganizationCreate,
    OrganizationUpdate,
)
from app.security.deps import UserPrincipal, assert_org_role, get_current_user
from app.services.audit import record_audit_event

router = APIRouter(prefix="/organizations", tags=["Organizations"])


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return f"{slug or 'org'}-{secrets.token_hex(3)}"


@router.get("")
def list_organizations(request: Request, user: UserPrincipal = Depends(get_current_user)):
    db = request.app.state.db
    rows = db.fetch_all(
        """
        SELECT o.id, o.name, o.slug, o.created_at, o.updated_at, om.role
        FROM organizations o
        JOIN organization_members om ON om.organization_id = o.id
        WHERE om.user_id = ? AND o.deleted_at IS NULL
        ORDER BY o.created_at ASC
        """,
        (user.user_id,),
    )
    return {"items": rows, "total": len(rows)}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_organization(
    payload: OrganizationCreate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    now = _utc_now()
    org_id = str(uuid.uuid4())
    proj_id = str(uuid.uuid4())
    slug = _slugify(payload.name)

    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO organizations (id, name, slug, created_by, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (org_id, payload.name.strip(), slug, user.user_id, now, now),
        )
        conn.execute(
            """
            INSERT INTO organization_members (id, organization_id, user_id, role, created_at, updated_at)
            VALUES (?, ?, ?, 'owner', ?, ?)
            """,
            (str(uuid.uuid4()), org_id, user.user_id, now, now),
        )
        conn.execute(
            """
            INSERT INTO projects (id, organization_id, name, slug, description, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (proj_id, org_id, "Default Project", "default-project", "Initial project", now, now),
        )

    record_audit_event(
        db,
        action="organization.created",
        resource_type="organization",
        resource_id=org_id,
        organization_id=org_id,
        actor_user_id=user.user_id,
    )
    return {
        "id": org_id,
        "name": payload.name.strip(),
        "slug": slug,
        "role": "owner",
        "default_project_id": proj_id,
        "created_at": now,
    }


@router.get("/{organization_id}")
def get_organization(
    organization_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    role = assert_org_role(db, user.user_id, organization_id)
    org = db.fetch_one(
        "SELECT id, name, slug, created_at, updated_at FROM organizations WHERE id = ? AND deleted_at IS NULL",
        (organization_id,),
    )
    if not org:
        raise HTTPException(status_code=404, detail="Organization not found.")
    org["role"] = role
    return org


@router.patch("/{organization_id}")
def update_organization(
    organization_id: str,
    payload: OrganizationUpdate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id, ("owner", "admin"))
    now = _utc_now()
    db.execute(
        "UPDATE organizations SET name = ?, updated_at = ? WHERE id = ? AND deleted_at IS NULL",
        (payload.name.strip(), now, organization_id),
    )
    record_audit_event(
        db,
        action="organization.updated",
        resource_type="organization",
        resource_id=organization_id,
        organization_id=organization_id,
        actor_user_id=user.user_id,
    )
    return db.fetch_one(
        "SELECT id, name, slug, created_at, updated_at FROM organizations WHERE id = ?",
        (organization_id,),
    )


@router.get("/{organization_id}/members")
def list_members(
    organization_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    rows = db.fetch_all(
        """
        SELECT om.id, om.user_id, u.email, u.full_name, om.role, om.created_at
        FROM organization_members om
        JOIN users u ON u.id = om.user_id
        WHERE om.organization_id = ? AND u.deleted_at IS NULL
        ORDER BY om.created_at ASC
        """,
        (organization_id,),
    )
    return {"items": rows, "total": len(rows)}


@router.post("/{organization_id}/members", status_code=status.HTTP_201_CREATED)
def add_member(
    organization_id: str,
    payload: MemberInviteRequest,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id, ("owner", "admin"))
    target = db.fetch_one(
        "SELECT id, email, full_name FROM users WHERE email = ? AND deleted_at IS NULL",
        (payload.email.strip().lower(),),
    )
    if not target:
        raise HTTPException(status_code=404, detail="Target user email not found.")
    existing = db.fetch_one(
        "SELECT id FROM organization_members WHERE organization_id = ? AND user_id = ?",
        (organization_id, target["id"]),
    )
    if existing:
        raise HTTPException(status_code=409, detail="User is already a member of this organization.")
    now = _utc_now()
    member_id = str(uuid.uuid4())
    db.execute(
        """
        INSERT INTO organization_members (id, organization_id, user_id, role, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (member_id, organization_id, target["id"], payload.role, now, now),
    )
    record_audit_event(
        db,
        action="organization.member_added",
        resource_type="organization_member",
        resource_id=member_id,
        organization_id=organization_id,
        actor_user_id=user.user_id,
        details={"target_user_id": target["id"], "role": payload.role},
    )
    return {
        "id": member_id,
        "user_id": target["id"],
        "email": target["email"],
        "full_name": target["full_name"],
        "role": payload.role,
    }


@router.patch("/{organization_id}/members/{member_user_id}")
def update_member_role(
    organization_id: str,
    member_user_id: str,
    payload: MemberRoleUpdate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id, ("owner", "admin"))
    row = db.fetch_one(
        "SELECT id FROM organization_members WHERE organization_id = ? AND user_id = ?",
        (organization_id, member_user_id),
    )
    if not row:
        raise HTTPException(status_code=404, detail="Member not found.")
    db.execute(
        "UPDATE organization_members SET role = ?, updated_at = ? WHERE id = ?",
        (payload.role, _utc_now(), row["id"]),
    )
    return {"user_id": member_user_id, "role": payload.role}
