"""NeuroRoute FastAPI application factory."""
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.health import router as health_router
from app.api.v1.api_keys import router as api_keys_router
from app.api.v1.auth import router as auth_router
from app.api.v1.inference import router as inference_router
from app.api.v1.models import router as models_router
from app.api.v1.operations import router as operations_router
from app.api.v1.organizations import router as organizations_router
from app.api.v1.projects import router as projects_router
from app.api.v1.routing import router as routing_router
from app.core.cache import InMemoryCache
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.db.database import Database
from app.inference.providers.base import CircuitBreaker
from app.inference.registry.service import seed_default_models
from app.middleware.security import SecurityAndRequestMiddleware
from app.observability.metrics import router as metrics_router
from app.ui.router import router as ui_router


def create_app(settings_override: Optional[Settings] = None) -> FastAPI:
    settings = settings_override or get_settings()
    configure_logging(settings.LOG_LEVEL)
    logger = get_logger("main")

    app = FastAPI(
        title="NeuroRoute API",
        description="Adaptive AI Inference & Orchestration Platform",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    db = Database(settings.sqlite_path)
    migrations_dir = Path(__file__).resolve().parent.parent / "migrations"
    applied = db.run_migrations(migrations_dir)
    if applied:
        logger.info("Applied database migrations: %s", ", ".join(applied))

    seeded = seed_default_models(db)
    if seeded:
        logger.info("Seeded %d default catalog models", seeded)

    app.state.settings = settings
    app.state.db = db
    app.state.cache = InMemoryCache()
    app.state.circuit_breaker = CircuitBreaker(failure_threshold=3, recovery_seconds=30.0)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(
        SecurityAndRequestMiddleware,
        max_body_bytes=settings.MAX_REQUEST_BODY_BYTES,
    )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        request_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": f"http_{exc.status_code}",
                    "message": str(exc.detail),
                    "request_id": request_id,
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        request_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed.",
                    "details": exc.errors(),
                    "request_id": request_id,
                }
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        request_id = getattr(request.state, "request_id", "unknown")
        logger.exception("Unhandled error for request_id=%s", request_id)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_server_error",
                    "message": "An unexpected internal error occurred.",
                    "request_id": request_id,
                }
            },
        )

    app.include_router(ui_router)
    app.include_router(health_router)
    app.include_router(metrics_router)

    v1 = APIRouter(prefix="/v1")
    v1.include_router(health_router)
    v1.include_router(auth_router)
    v1.include_router(organizations_router)
    v1.include_router(projects_router)
    v1.include_router(api_keys_router)
    v1.include_router(models_router)
    v1.include_router(routing_router)
    v1.include_router(inference_router)
    v1.include_router(operations_router)
    app.include_router(v1)

    return app


app = create_app()
