"""Project management endpoints with strict tenant isolation."""
import re
import secrets
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.schemas.auth import ProjectCreate, ProjectUpdate
from app.security.deps import (
    UserPrincipal,
    assert_org_role,
    get_current_user,
)
from app.services.audit import record_audit_event

router = APIRouter(prefix="/projects", tags=["Projects"])


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return f"{slug or 'proj'}-{secrets.token_hex(2)}"


@router.get("")
def list_projects(
    request: Request,
    organization_id: Optional[str] = Query(default=None),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    if organization_id:
        assert_org_role(db, user.user_id, organization_id)
        rows = db.fetch_all(
            """
            SELECT p.*
            FROM projects p
            WHERE p.organization_id = ? AND p.deleted_at IS NULL
            ORDER BY p.created_at ASC
            """,
            (organization_id,),
        )
    else:
        rows = db.fetch_all(
            """
            SELECT p.*
            FROM projects p
            JOIN organization_members om ON om.organization_id = p.organization_id
            WHERE om.user_id = ? AND p.deleted_at IS NULL
            ORDER BY p.created_at ASC
            """,
            (user.user_id,),
        )
    return {"items": rows, "total": len(rows)}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_project(
    payload: ProjectCreate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, payload.organization_id, ("owner", "admin", "developer"))
    now = _utc_now()
    proj_id = str(uuid.uuid4())
    slug = _slugify(payload.name)
    db.execute(
        """
        INSERT INTO projects (
            id, organization_id, name, slug, description, retention_days, redact_pii, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            proj_id,
            payload.organization_id,
            payload.name.strip(),
            slug,
            payload.description,
            payload.retention_days,
            1 if payload.redact_pii else 0,
            now,
            now,
        ),
    )
    record_audit_event(
        db,
        action="project.created",
        resource_type="project",
        resource_id=proj_id,
        organization_id=payload.organization_id,
        project_id=proj_id,
        actor_user_id=user.user_id,
    )
    return db.fetch_one("SELECT * FROM projects WHERE id = ?", (proj_id,))


@router.get("/{project_id}")
def get_project(
    project_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    proj = db.fetch_one(
        "SELECT * FROM projects WHERE id = ? AND deleted_at IS NULL", (project_id,)
    )
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    assert_org_role(db, user.user_id, proj["organization_id"])
    return proj


@router.patch("/{project_id}")
def update_project(
    project_id: str,
    payload: ProjectUpdate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    proj = db.fetch_one(
        "SELECT * FROM projects WHERE id = ? AND deleted_at IS NULL", (project_id,)
    )
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    assert_org_role(db, user.user_id, proj["organization_id"], ("owner", "admin", "developer"))

    name = payload.name.strip() if payload.name is not None else proj["name"]
    description = payload.description if payload.description is not None else proj["description"]
    retention_days = payload.retention_days if payload.retention_days is not None else proj["retention_days"]
    redact_pii = (1 if payload.redact_pii else 0) if payload.redact_pii is not None else proj["redact_pii"]
    now = _utc_now()
    db.execute(
        """
        UPDATE projects SET name = ?, description = ?, retention_days = ?, redact_pii = ?, updated_at = ?
        WHERE id = ?
        """,
        (name, description, retention_days, redact_pii, now, project_id),
    )
    return db.fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))


@router.delete("/{project_id}")
def delete_project(
    project_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    proj = db.fetch_one(
        "SELECT * FROM projects WHERE id = ? AND deleted_at IS NULL", (project_id,)
    )
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    assert_org_role(db, user.user_id, proj["organization_id"], ("owner", "admin"))
    now = _utc_now()
    db.execute("UPDATE projects SET deleted_at = ?, updated_at = ? WHERE id = ?", (now, now, project_id))
    record_audit_event(
        db,
        action="project.deleted",
        resource_type="project",
        resource_id=project_id,
        organization_id=proj["organization_id"],
        project_id=project_id,
        actor_user_id=user.user_id,
    )
    return {"status": "deleted", "id": project_id}
