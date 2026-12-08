"""Pydantic schemas for authentication, organizations, projects, and API keys."""
from typing import List, Optional
from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field(..., min_length=1, max_length=120)
    organization_name: Optional[str] = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    email: str
    password: str


class RefreshRequest(BaseModel):
    refresh_token: Optional[str] = None


class OrganizationCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)


class OrganizationUpdate(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)


class MemberInviteRequest(BaseModel):
    email: str
    role: str = Field(default="developer", regex="^(owner|admin|developer|viewer)$")


class MemberRoleUpdate(BaseModel):
    role: str = Field(..., regex="^(owner|admin|developer|viewer)$")


class ProjectCreate(BaseModel):
    organization_id: str
    name: str = Field(..., min_length=2, max_length=120)
    description: str = Field(default="", max_length=500)
    retention_days: int = Field(default=30, ge=1, le=3650)
    redact_pii: bool = False


class ProjectUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    description: Optional[str] = Field(default=None, max_length=500)
    retention_days: Optional[int] = Field(default=None, ge=1, le=3650)
    redact_pii: Optional[bool] = None


class ApiKeyCreate(BaseModel):
    organization_id: str
    project_id: str
    name: str = Field(..., min_length=2, max_length=100)
    scopes: List[str] = Field(default_factory=lambda: ["inference:write", "inference:read"])
    rate_limit_per_minute: int = Field(default=60, ge=1, le=10000)
