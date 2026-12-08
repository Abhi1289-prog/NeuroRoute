"""Health check endpoints."""
from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

router = APIRouter(tags=["Health"])


@router.get("/health")
def liveness():
    return {"status": "ok", "service": "neuroroute-api"}


@router.get("/health/ready")
def readiness(request: Request):
    db = request.app.state.db
    db_ok = db.health_check()
    payload = {
        "status": "ready" if db_ok else "degraded",
        "checks": {"database": "ok" if db_ok else "error"},
    }
    code = status.HTTP_200_OK if db_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content=payload)
