"""Inference REST and SSE Streaming endpoints."""
import json
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.security.deps import TenantPrincipal, get_inference_principal
from app.services.orchestrator import InferenceOrchestrator

router = APIRouter(prefix="/inference", tags=["Inference"])


class InferenceRequestSchema(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32000)
    system_prompt: str = Field(default="", max_length=8000)
    modality: str = Field(default="text")
    routing_mode: Optional[str] = Field(default=None, regex="^(automatic|manual)$")
    model_category: Optional[str] = Field(default=None, regex="^(small|medium|high|premium)$")
    model_id: Optional[str] = None
    rag_enabled: Optional[bool] = None
    tools_enabled: Optional[bool] = None
    verification_enabled: Optional[bool] = None
    max_tokens: Optional[int] = Field(default=None, ge=16, le=32768)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_cost_usd: Optional[float] = Field(default=None, gt=0.0)
    max_latency_ms: Optional[float] = Field(default=None, gt=0.0)


@router.post("")
async def run_inference(
    payload: InferenceRequestSchema,
    request: Request,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    principal: TenantPrincipal = Depends(get_inference_principal),
):
    orch = InferenceOrchestrator(
        request.app.state.db,
        request.app.state.settings,
        request.app.state.circuit_breaker,
    )
    return await orch.run(
        principal=principal,
        prompt=payload.prompt,
        system_prompt=payload.system_prompt,
        modality=payload.modality,
        routing_mode=payload.routing_mode,
        model_category=payload.model_category,
        model_id=payload.model_id,
        rag_enabled=payload.rag_enabled,
        tools_enabled=payload.tools_enabled,
        verification_enabled=payload.verification_enabled,
        max_tokens=payload.max_tokens,
        temperature=payload.temperature,
        max_cost_usd=payload.max_cost_usd,
        max_latency_ms=payload.max_latency_ms,
        idempotency_key=idempotency_key,
    )


@router.post("/stream")
async def stream_inference(
    payload: InferenceRequestSchema,
    request: Request,
    principal: TenantPrincipal = Depends(get_inference_principal),
):
    orch = InferenceOrchestrator(
        request.app.state.db,
        request.app.state.settings,
        request.app.state.circuit_breaker,
    )
    result = await orch.run(
        principal=principal,
        prompt=payload.prompt,
        system_prompt=payload.system_prompt,
        modality=payload.modality,
        routing_mode=payload.routing_mode,
        model_category=payload.model_category,
        model_id=payload.model_id,
        rag_enabled=payload.rag_enabled,
        tools_enabled=payload.tools_enabled,
        verification_enabled=payload.verification_enabled,
        max_tokens=payload.max_tokens,
        temperature=payload.temperature,
        max_cost_usd=payload.max_cost_usd,
        max_latency_ms=payload.max_latency_ms,
    )

    async def event_stream():
        words = result["output"].split(" ")
        for i, w in enumerate(words):
            delta = w + (" " if i < len(words) - 1 else "")
            yield f"event: delta\ndata: {json.dumps({'delta': delta})}\n\n"
        meta = {
            "request_id": result["request_id"],
            "execution_id": result["execution_id"],
            "model": result["model"],
            "analysis": result["analysis"],
            "usage": result["usage"],
        }
        yield f"event: done\ndata: {json.dumps(meta)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get("/{request_id}")
def get_inference(
    request_id: str,
    request: Request,
    principal: TenantPrincipal = Depends(get_inference_principal),
):
    orch = InferenceOrchestrator(
        request.app.state.db,
        request.app.state.settings,
        request.app.state.circuit_breaker,
    )
    res = orch.get_request_result(principal.organization_id, request_id)
    if not res:
        raise HTTPException(status_code=404, detail="Inference request not found.")
    return res
