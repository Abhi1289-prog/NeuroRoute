"""Audit logging service for security and tenant actions."""
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional


def record_audit_event(
    db: Any,
    action: str,
    resource_type: str,
    resource_id: str = "",
    organization_id: Optional[str] = None,
    project_id: Optional[str] = None,
    actor_user_id: Optional[str] = None,
    actor_api_key_id: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    ip_address: str = "",
) -> None:
    db.execute(
        """
        INSERT INTO audit_logs (
            id, organization_id, project_id, actor_user_id, actor_api_key_id,
            action, resource_type, resource_id, details_json, ip_address, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(uuid.uuid4()),
            organization_id,
            project_id,
            actor_user_id,
            actor_api_key_id,
            action,
            resource_type,
            resource_id,
            json.dumps(details or {}),
            ip_address,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
