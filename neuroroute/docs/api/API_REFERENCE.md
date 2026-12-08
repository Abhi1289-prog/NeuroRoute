# NeuroRoute REST API Reference (`/v1`)

Interactive OpenAPI documentation is served at `/docs` and `/redoc`.

## Endpoints

- **Auth**: `POST /v1/auth/register`, `POST /v1/auth/login`, `POST /v1/auth/refresh`, `POST /v1/auth/logout`, `GET /v1/auth/me`
- **Organizations**: `GET/POST /v1/organizations`, `GET/PATCH /v1/organizations/{id}`, `GET/POST /v1/organizations/{id}/members`, `PATCH /v1/organizations/{id}/members/{user_id}`
- **Projects**: `GET/POST /v1/projects`, `GET/PATCH/DELETE /v1/projects/{id}`
- **API Keys**: `GET/POST /v1/api-keys`, `DELETE /v1/api-keys/{id}`, `POST /v1/api-keys/{id}/rotate`
- **Inference**: `POST /v1/inference`, `POST /v1/inference/stream` (SSE), `GET /v1/inference/{request_id}`
- **Models & Providers**: `GET/POST /v1/models`, `PATCH/DELETE /v1/models/{id}`, `POST /v1/models/{id}/health-check`, `GET/POST /v1/providers/connections`
- **Routing**: `GET/POST /v1/routing-policies`, `PATCH /v1/routing-policies/{id}`, `POST /v1/routing-policies/{id}/activate`
- **Executions & Telemetry**: `GET /v1/executions`, `GET /v1/executions/{id}`, `GET /v1/executions/{id}/graph`, `GET /v1/analytics/{overview,cost,latency,models}`, `GET /v1/logs`, `GET /metrics`
- **Knowledge & Tools**: `GET/POST /v1/knowledge/sources`, `POST /v1/knowledge/upload`, `DELETE /v1/knowledge/sources/{id}`, `GET /v1/tools`, `GET /v1/evaluations`

## Error Envelope

All errors return `{ "error": { "code": "...", "message": "...", "request_id": "req_..." } }`.
