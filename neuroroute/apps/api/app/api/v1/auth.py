"""Authentication endpoints: register, login, refresh token rotation, logout, me."""
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.schemas.auth import LoginRequest, RefreshRequest, RegisterRequest
from app.security.crypto import (
    create_access_token,
    hash_password,
    hash_token,
    verify_password,
)
from app.security.deps import UserPrincipal, get_current_user
from app.services.audit import record_audit_event

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return f"{slug or 'org'}-{secrets.token_hex(3)}"


def _issue_session(db, settings, response: Response, user_id: str, email: str):
    access_token = create_access_token(
        user_id=user_id,
        email=email,
        secret_key=settings.JWT_SECRET_KEY,
        expires_minutes=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES,
    )
    raw_refresh = f"nr_ref_{secrets.token_urlsafe(36)}"
    refresh_id = str(uuid.uuid4())
    now = _utc_now()
    expires_at = (now + timedelta(days=settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS)).isoformat()
    db.execute(
        """
        INSERT INTO refresh_tokens (id, user_id, token_hash, expires_at, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (refresh_id, user_id, hash_token(raw_refresh), expires_at, now.isoformat()),
    )
    response.set_cookie(
        key="nr_access_token",
        value=access_token,
        httponly=True,
        samesite="lax",
        secure=settings.APP_ENV == "production",
        max_age=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )
    response.set_cookie(
        key="nr_refresh_token",
        value=raw_refresh,
        httponly=True,
        samesite="lax",
        secure=settings.APP_ENV == "production",
        max_age=settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS * 86400,
    )
    return access_token, raw_refresh


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, request: Request, response: Response):
    db = request.app.state.db
    settings = request.app.state.settings
    email = payload.email.strip().lower()

    existing = db.fetch_one("SELECT id FROM users WHERE email = ?", (email,))
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    now = _utc_now().isoformat()
    user_id = str(uuid.uuid4())
    org_id = str(uuid.uuid4())
    proj_id = str(uuid.uuid4())
    org_name = (payload.organization_name or f"{payload.full_name.strip()}'s Workspace").strip()

    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO users (id, email, full_name, password_hash, is_active, is_email_verified, created_at, updated_at)
            VALUES (?, ?, ?, ?, 1, 0, ?, ?)
            """,
            (user_id, email, payload.full_name.strip(), hash_password(payload.password), now, now),
        )
        conn.execute(
            """
            INSERT INTO organizations (id, name, slug, created_by, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (org_id, org_name, _slugify(org_name), user_id, now, now),
        )
        conn.execute(
            """
            INSERT INTO organization_members (id, organization_id, user_id, role, created_at, updated_at)
            VALUES (?, ?, ?, 'owner', ?, ?)
            """,
            (str(uuid.uuid4()), org_id, user_id, now, now),
        )
        conn.execute(
            """
            INSERT INTO projects (id, organization_id, name, slug, description, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (proj_id, org_id, "Default Project", "default-project", "Initial NeuroRoute project", now, now),
        )

    access_token, refresh_token = _issue_session(db, settings, response, user_id, email)
    record_audit_event(
        db,
        action="user.registered",
        resource_type="user",
        resource_id=user_id,
        organization_id=org_id,
        project_id=proj_id,
        actor_user_id=user_id,
    )
    return {
        "user": {"id": user_id, "email": email, "full_name": payload.full_name.strip()},
        "default_organization": {"id": org_id, "name": org_name, "role": "owner"},
        "default_project": {"id": proj_id, "name": "Default Project"},
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
    }


@router.post("/login")
def login(payload: LoginRequest, request: Request, response: Response):
    db = request.app.state.db
    settings = request.app.state.settings
    email = payload.email.strip().lower()

    user = db.fetch_one(
        "SELECT * FROM users WHERE email = ? AND deleted_at IS NULL",
        (email,),
    )
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is disabled.",
        )

    access_token, refresh_token = _issue_session(db, settings, response, user["id"], user["email"])
    record_audit_event(
        db,
        action="user.logged_in",
        resource_type="user",
        resource_id=user["id"],
        actor_user_id=user["id"],
    )
    return {
        "user": {"id": user["id"], "email": user["email"], "full_name": user["full_name"]},
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
    }


@router.post("/refresh")
def refresh_session(payload: RefreshRequest, request: Request, response: Response):
    db = request.app.state.db
    settings = request.app.state.settings
    raw_token = (payload.refresh_token or request.cookies.get("nr_refresh_token", "")).strip()
    if not raw_token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token required.")

    token_row = db.fetch_one(
        "SELECT * FROM refresh_tokens WHERE token_hash = ?",
        (hash_token(raw_token),),
    )
    if not token_row or token_row["revoked_at"] is not None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or revoked refresh token.")

    if datetime.fromisoformat(token_row["expires_at"]) < _utc_now():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token expired.")

    user = db.fetch_one(
        "SELECT id, email, full_name, is_active FROM users WHERE id = ? AND deleted_at IS NULL",
        (token_row["user_id"],),
    )
    if not user or not user["is_active"]:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not active.")

    now_iso = _utc_now().isoformat()
    access_token, new_refresh = _issue_session(db, settings, response, user["id"], user["email"])
    db.execute(
        "UPDATE refresh_tokens SET revoked_at = ? WHERE id = ?",
        (now_iso, token_row["id"]),
    )
    return {
        "access_token": access_token,
        "refresh_token": new_refresh,
        "token_type": "bearer",
    }


@router.post("/logout")
def logout(request: Request, response: Response):
    db = request.app.state.db
    raw_refresh = request.cookies.get("nr_refresh_token", "").strip()
    if raw_refresh:
        db.execute(
            "UPDATE refresh_tokens SET revoked_at = ? WHERE token_hash = ? AND revoked_at IS NULL",
            (_utc_now().isoformat(), hash_token(raw_refresh)),
        )
    response.delete_cookie("nr_access_token")
    response.delete_cookie("nr_refresh_token")
    return {"status": "logged_out"}


@router.get("/me")
def me(request: Request, user: UserPrincipal = Depends(get_current_user)):
    db = request.app.state.db
    orgs = db.fetch_all(
        """
        SELECT o.id, o.name, o.slug, om.role
        FROM organizations o
        JOIN organization_members om ON om.organization_id = o.id
        WHERE om.user_id = ? AND o.deleted_at IS NULL
        ORDER BY o.created_at ASC
        """,
        (user.user_id,),
    )
    return {
        "user": {"id": user.user_id, "email": user.email, "full_name": user.full_name},
        "organizations": orgs,
    }
