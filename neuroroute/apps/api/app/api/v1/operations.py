"""Executions, Analytics, Knowledge/RAG, Tools, Evaluations, and Logs endpoints."""
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from pydantic import BaseModel

from app.inference.rag.service import MAX_LONG_TEXT_CHARS, RagService
from app.inference.tools.router import BUILTIN_TOOLS
from app.security.deps import (
    UserPrincipal,
    assert_org_role,
    assert_project_in_org,
    get_current_user,
)

router = APIRouter(tags=["Operations & Observability"])


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _redact_text(text: str) -> str:
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL_REDACTED]", text)
    text = re.sub(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "[PHONE_REDACTED]", text)
    return text


class KnowledgeSourceCreate(BaseModel):
    organization_id: str
    project_id: str
    name: str
    description: str = ""


class KnowledgeTextCreate(BaseModel):
    organization_id: str
    project_id: str
    title: str
    description: str = ""
    text: str
    source_id: Optional[str] = None


class KnowledgeDocumentUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    text: Optional[str] = None


class EvaluationCreate(BaseModel):
    organization_id: str
    project_id: str
    execution_id: str
    notes: str = ""


@router.get("/executions")
def list_executions(
    request: Request,
    organization_id: str = Query(...),
    project_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    if project_id:
        assert_project_in_org(db, project_id, organization_id)
        rows = db.fetch_all(
            """
            SELECT e.*, ir.task_category, ir.complexity_score, ir.routing_mode, ir.prompt_preview,
                   m.display_name AS model_display_name, m.model_identifier
            FROM executions e
            JOIN inference_requests ir ON ir.id = e.request_id
            LEFT JOIN models m ON m.id = e.selected_model_id
            WHERE e.organization_id = ? AND e.project_id = ?
            ORDER BY e.started_at DESC LIMIT ?
            """,
            (organization_id, project_id, limit),
        )
    else:
        rows = db.fetch_all(
            """
            SELECT e.*, ir.task_category, ir.complexity_score, ir.routing_mode, ir.prompt_preview,
                   m.display_name AS model_display_name, m.model_identifier
            FROM executions e
            JOIN inference_requests ir ON ir.id = e.request_id
            LEFT JOIN models m ON m.id = e.selected_model_id
            WHERE e.organization_id = ?
            ORDER BY e.started_at DESC LIMIT ?
            """,
            (organization_id, limit),
        )
    return {"items": rows, "total": len(rows)}


@router.get("/executions/{execution_id}")
def get_execution(
    execution_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    exe = db.fetch_one("SELECT * FROM executions WHERE id = ?", (execution_id,))
    if not exe:
        raise HTTPException(status_code=404, detail="Execution not found.")
    assert_org_role(db, user.user_id, exe["organization_id"])
    req = db.fetch_one("SELECT * FROM inference_requests WHERE id = ?", (exe["request_id"],))
    resp = db.fetch_one("SELECT * FROM inference_responses WHERE execution_id = ?", (execution_id,))
    ev = db.fetch_one("SELECT * FROM evaluation_results WHERE execution_id = ?", (execution_id,))
    return {"execution": exe, "request": req, "response": resp, "evaluation": ev}


@router.get("/executions/{execution_id}/graph")
def get_execution_graph(
    execution_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    exe = db.fetch_one("SELECT * FROM executions WHERE id = ?", (execution_id,))
    if not exe:
        raise HTTPException(status_code=404, detail="Execution not found.")
    assert_org_role(db, user.user_id, exe["organization_id"])
    nodes = db.fetch_all(
        "SELECT * FROM execution_nodes WHERE execution_id = ? ORDER BY rowid ASC",
        (execution_id,),
    )
    for n in nodes:
        n["output"] = json.loads(n.pop("output_json", "{}") or "{}")
        n["metadata"] = json.loads(n.pop("metadata_json", "{}") or "{}")
    edges = db.fetch_all(
        "SELECT source_node_key AS source, target_node_key AS target, condition_label AS condition FROM execution_edges WHERE execution_id = ?",
        (execution_id,),
    )
    return {"execution_id": execution_id, "nodes": nodes, "edges": edges}


@router.get("/analytics/overview")
def analytics_overview(
    request: Request,
    organization_id: str = Query(...),
    project_id: Optional[str] = Query(default=None),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    where = "organization_id = ?" + (" AND project_id = ?" if project_id else "")
    params = (organization_id, project_id) if project_id else (organization_id,)

    rows = db.fetch_all(
        f"SELECT status, total_latency_ms, total_tokens, estimated_cost_usd, escalated, selected_provider FROM executions WHERE {where}",
        params,
    )
    total = len(rows)
    if total == 0:
        return {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "average_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "average_evaluation_score": None,
            "escalation_rate": 0.0,
        }

    latencies = sorted(float(r["total_latency_ms"] or 0.0) for r in rows)
    p95_idx = min(total - 1, int(0.95 * (total - 1)))
    eval_row = db.fetch_one(
        f"SELECT AVG(overall_score) AS avg_score FROM evaluation_results WHERE {where}",
        params,
    )
    return {
        "total_requests": total,
        "successful_requests": sum(1 for r in rows if r["status"] == "completed"),
        "failed_requests": sum(1 for r in rows if r["status"] != "completed"),
        "average_latency_ms": round(sum(latencies) / total, 2),
        "p95_latency_ms": round(latencies[p95_idx], 2),
        "total_tokens": sum(int(r["total_tokens"] or 0) for r in rows),
        "estimated_cost_usd": round(sum(float(r["estimated_cost_usd"] or 0.0) for r in rows), 6),
        "average_evaluation_score": round(float(eval_row["avg_score"]), 3) if eval_row and eval_row["avg_score"] is not None else None,
        "escalation_rate": round(sum(1 for r in rows if r["escalated"]) / total, 3),
    }


@router.get("/analytics/cost")
def analytics_cost(
    request: Request,
    organization_id: str = Query(...),
    project_id: Optional[str] = Query(default=None),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    where = "organization_id = ?" + (" AND project_id = ?" if project_id else "")
    params = (organization_id, project_id) if project_id else (organization_id,)
    by_provider = db.fetch_all(
        f"SELECT provider, SUM(cost_usd) AS total_cost_usd, SUM(total_tokens) AS total_tokens, COUNT(*) AS requests FROM usage_records WHERE {where} GROUP BY provider",
        params,
    )
    return {"by_provider": by_provider}


@router.get("/analytics/latency")
def analytics_latency(
    request: Request,
    organization_id: str = Query(...),
    project_id: Optional[str] = Query(default=None),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    where = "organization_id = ?" + (" AND project_id = ?" if project_id else "")
    params = (organization_id, project_id) if project_id else (organization_id,)
    lats = sorted(
        float(r["total_latency_ms"] or 0.0)
        for r in db.fetch_all(f"SELECT total_latency_ms FROM executions WHERE {where}", params)
    )
    if not lats:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "samples": 0}
    n = len(lats)
    return {
        "p50_ms": round(lats[int(0.50 * (n - 1))], 2),
        "p95_ms": round(lats[int(0.95 * (n - 1))], 2),
        "p99_ms": round(lats[int(0.99 * (n - 1))], 2),
        "samples": n,
    }


@router.get("/analytics/models")
def analytics_models(
    request: Request,
    organization_id: str = Query(...),
    project_id: Optional[str] = Query(default=None),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    where = "e.organization_id = ?" + (" AND e.project_id = ?" if project_id else "")
    params = (organization_id, project_id) if project_id else (organization_id,)
    rows = db.fetch_all(
        f"""
        SELECT COALESCE(m.display_name, e.selected_provider) AS model_name,
               e.selected_provider AS provider,
               COUNT(*) AS requests,
               AVG(e.total_latency_ms) AS avg_latency_ms,
               SUM(e.total_tokens) AS total_tokens,
               SUM(e.estimated_cost_usd) AS total_cost_usd
        FROM executions e
        LEFT JOIN models m ON m.id = e.selected_model_id
        WHERE {where}
        GROUP BY model_name, provider
        ORDER BY requests DESC
        """,
        params,
    )
    return {"items": rows}


@router.get("/knowledge/sources")
def list_knowledge_sources(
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
        SELECT ks.*, (SELECT COUNT(*) FROM knowledge_documents kd WHERE kd.source_id = ks.id) AS document_count
        FROM knowledge_sources ks
        WHERE ks.organization_id = ? AND ks.project_id = ?
        ORDER BY ks.created_at DESC
        """,
        (organization_id, project_id),
    )
    return {"items": rows, "total": len(rows)}


@router.post("/knowledge/sources", status_code=status.HTTP_201_CREATED)
def create_knowledge_source(
    payload: KnowledgeSourceCreate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, payload.organization_id, ("owner", "admin", "developer"))
    assert_project_in_org(db, payload.project_id, payload.organization_id)
    return RagService(db).create_source(
        payload.organization_id, payload.project_id, payload.name, payload.description
    )


@router.post("/knowledge/upload", status_code=status.HTTP_201_CREATED)
async def upload_knowledge_document(
    request: Request,
    organization_id: str = Form(...),
    project_id: str = Form(...),
    source_id: str = Form(...),
    file: UploadFile = File(...),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id, ("owner", "admin", "developer"))
    assert_project_in_org(db, project_id, organization_id)
    raw = await file.read()
    if len(raw) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 5 MB limit.")
    try:
        return RagService(db).ingest_document(
            organization_id,
            project_id,
            source_id,
            file.filename or "document.txt",
            raw,
            file.content_type or "text/plain",
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/knowledge/sources/{source_id}")
def delete_knowledge_source(
    source_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    src = db.fetch_one("SELECT * FROM knowledge_sources WHERE id = ?", (source_id,))
    if not src:
        raise HTTPException(status_code=404, detail="Knowledge source not found.")
    assert_org_role(db, user.user_id, src["organization_id"], ("owner", "admin", "developer"))
    db.execute("DELETE FROM knowledge_sources WHERE id = ?", (source_id,))
    return {"status": "deleted", "id": source_id}


@router.get("/knowledge/documents")
def list_knowledge_documents(
    request: Request,
    organization_id: str = Query(...),
    project_id: str = Query(...),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    assert_project_in_org(db, project_id, organization_id)
    docs = RagService(db).list_documents(organization_id, project_id)
    return {"items": docs, "total": len(docs), "max_text_chars": MAX_LONG_TEXT_CHARS}


@router.post("/knowledge/text", status_code=status.HTTP_201_CREATED)
def ingest_knowledge_text(
    payload: KnowledgeTextCreate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, payload.organization_id, ("owner", "admin", "developer"))
    assert_project_in_org(db, payload.project_id, payload.organization_id)
    if len(payload.text.strip()) > MAX_LONG_TEXT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Knowledge text exceeds maximum limit of {MAX_LONG_TEXT_CHARS} characters.",
        )
    try:
        return RagService(db).ingest_long_text(
            organization_id=payload.organization_id,
            project_id=payload.project_id,
            title=payload.title,
            text=payload.text,
            description=payload.description,
            source_id=payload.source_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.patch("/knowledge/documents/{document_id}")
def update_knowledge_document(
    document_id: str,
    payload: KnowledgeDocumentUpdate,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    doc = db.fetch_one("SELECT * FROM knowledge_documents WHERE id = ?", (document_id,))
    if not doc:
        raise HTTPException(status_code=404, detail="Knowledge document not found.")
    assert_org_role(db, user.user_id, doc["organization_id"], ("owner", "admin", "developer"))
    if payload.text is not None and len(payload.text.strip()) > MAX_LONG_TEXT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Knowledge text exceeds maximum limit of {MAX_LONG_TEXT_CHARS} characters.",
        )
    try:
        return RagService(db).update_long_text_document(
            organization_id=doc["organization_id"],
            project_id=doc["project_id"],
            document_id=document_id,
            title=payload.title,
            description=payload.description,
            text=payload.text,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/knowledge/documents/{document_id}/reprocess")
def reprocess_knowledge_document(
    document_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    doc = db.fetch_one("SELECT * FROM knowledge_documents WHERE id = ?", (document_id,))
    if not doc:
        raise HTTPException(status_code=404, detail="Knowledge document not found.")
    assert_org_role(db, user.user_id, doc["organization_id"], ("owner", "admin", "developer"))
    try:
        return RagService(db).reprocess_document(doc["organization_id"], doc["project_id"], document_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.delete("/knowledge/documents/{document_id}")
def delete_knowledge_document(
    document_id: str,
    request: Request,
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    doc = db.fetch_one("SELECT * FROM knowledge_documents WHERE id = ?", (document_id,))
    if not doc:
        raise HTTPException(status_code=404, detail="Knowledge document not found.")
    assert_org_role(db, user.user_id, doc["organization_id"], ("owner", "admin", "developer"))
    deleted = RagService(db).delete_document(doc["organization_id"], doc["project_id"], document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Knowledge document not found.")
    return {"status": "deleted", "id": document_id}


@router.get("/tools")
def list_tools(request: Request, user: UserPrincipal = Depends(get_current_user)):
    return {"items": BUILTIN_TOOLS, "total": len(BUILTIN_TOOLS)}


@router.get("/evaluations")
def list_evaluations(
    request: Request,
    organization_id: str = Query(...),
    project_id: Optional[str] = Query(default=None),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    where = "organization_id = ?" + (" AND project_id = ?" if project_id else "")
    params = (organization_id, project_id) if project_id else (organization_id,)
    rows = db.fetch_all(
        f"SELECT * FROM evaluation_results WHERE {where} ORDER BY created_at DESC LIMIT 100",
        params,
    )
    return {"items": rows, "total": len(rows)}


@router.get("/logs")
def list_logs(
    request: Request,
    organization_id: str = Query(...),
    project_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    user: UserPrincipal = Depends(get_current_user),
):
    db = request.app.state.db
    assert_org_role(db, user.user_id, organization_id)
    where = "ir.organization_id = ?" + (" AND ir.project_id = ?" if project_id else "")
    params = (organization_id, project_id, limit) if project_id else (organization_id, limit)
    rows = db.fetch_all(
        f"""
        SELECT ir.id AS request_id, ir.created_at, ir.project_id, ir.prompt_preview,
               ir.task_category, ir.complexity_score, ir.routing_mode, ir.status,
               p.redact_pii, e.id AS execution_id, e.selected_provider, e.total_latency_ms,
               e.total_tokens, e.estimated_cost_usd, e.escalated,
               m.display_name AS model_display_name
        FROM inference_requests ir
        JOIN projects p ON p.id = ir.project_id
        LEFT JOIN executions e ON e.request_id = ir.id
        LEFT JOIN models m ON m.id = e.selected_model_id
        WHERE {where}
        ORDER BY ir.created_at DESC LIMIT ?
        """,
        params,
    )
    for r in rows:
        if r.get("redact_pii"):
            r["prompt_preview"] = _redact_text(r["prompt_preview"])
    return {"items": rows, "total": len(rows)}
