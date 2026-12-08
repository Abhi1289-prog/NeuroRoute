# ADR-001: Runtime Stack & Offline Sandbox Adaptations

## Status
Accepted

## Context
NeuroRoute's target production stack specifies FastAPI + PostgreSQL + Redis + Next.js. In the current offline build & verification environment:
- Available: Python 3.11.2 (`fastapi 0.92.0`, `pydantic 1.10.4`, `uvicorn 0.17.6`, `httpx 0.23.3`, `cryptography 38.0.4`, `numpy 2.1.3`, `pypdf`, `python-docx`, `sqlite3 3.40.1`, `unittest`), Node.js 18.20.4.
- Unavailable offline: `sqlalchemy`, `alembic`, `psycopg2`, `redis`, `networkx`, `pytest`, and npm `node_modules` (no outbound network for `pip install` or `npm install`).

## Decisions
1. **Database Layer (`app/db/database.py` + `migrations/*.sql`)**: Use PostgreSQL-compatible SQL migrations (`001_initial_schema.sql`) executed by a lightweight, thread-safe Python SQLite 3.40+ driver in local/sandbox mode with `PRAGMA foreign_keys = ON` and WAL mode, preserving clean repository boundaries for PostgreSQL in Docker/production.
2. **Cache & Rate Limiting (`app/core/cache.py`)**: Implement an in-memory TTL cache and sliding-window rate limiter behind a clean interface, with `REDIS_URL` configuration ready for Redis in Docker/production.
3. **Graph Execution (`app/inference/planner/` & `executor/`)**: Implement a custom typed DAG planner and `asyncio` executor (Kahn's topological sort + cycle detection + conditional branching + parallel node execution) instead of `networkx`.
4. **Frontend Delivery (`apps/web/` + `apps/api/app/ui/`)**: Scaffold the Next.js App Router + TypeScript codebase in `apps/web/` for connected environments, AND serve a zero-dependency, live-connected SaaS Web Console directly from FastAPI (`/app`) so all dashboard views, Playground, Execution Graph SVG viewer, and Analytics work live against `/v1` in this environment without mocked data.
5. **Testing**: Use Python's built-in `unittest` + `fastapi.testclient.TestClient` for deterministic, runnable automated tests.
