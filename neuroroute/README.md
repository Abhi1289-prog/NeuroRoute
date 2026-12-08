# NeuroRoute

**Adaptive AI Inference & Orchestration Platform**

NeuroRoute dynamically analyzes incoming AI requests, estimates task complexity (0–10), selects the optimal model across cost/latency/quality objectives, constructs and executes a validated Directed Acyclic Graph (DAG) with optional RAG, controlled tools, multimodal checks, independent verification, and evidence-driven escalation.

## Repository Structure

```
neuroroute/
├── apps/
│   ├── api/                 # FastAPI backend, inference engine, migrations, tests, embedded SaaS Console
│   └── web/                 # Next.js App Router + TypeScript SaaS frontend scaffold
├── sdks/
│   ├── python/              # Official Python SDK (`neuroroute`)
│   └── typescript/          # Official TypeScript SDK (`@neuroroute/sdk`)
├── infrastructure/
│   ├── docker/              # API & Web Dockerfiles
│   └── monitoring/          # Prometheus & Grafana configurations
├── docs/                    # Architecture, DB, API, SDK, Security, Deployment, Benchmarking, ADRs
└── scripts/                 # Benchmarking & utility scripts
```

## Quick Start (Local / Python 3.11)

```bash
cd neuroroute/apps/api
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- **SaaS Web Console**: `http://localhost:8000/console`
- **OpenAPI / Swagger Docs**: `http://localhost:8000/docs`
- **Prometheus Metrics**: `http://localhost:8000/metrics`
- **Health Checks**: `GET /health` and `GET /health/ready`

## Running Tests

```bash
cd neuroroute/apps/api
python3 -m unittest discover -s tests -p "test_phase*.py" -v
```

All 27 automated tests pass (`test_phase1` through `test_phase9`).

## Implementation Status & Environment Notes

- **Verified & Tested**: Multi-tenant Auth/RBAC/API keys, Model Registry & Circuit Breaker, Request Analyzer, Complexity Estimator, Adaptive Selector, Dynamic DAG Planner/Executor, Tenant-isolated RAG, SSRF-protected Tool Router & Python Sandbox, Quality Evaluator, Escalation Controller, Budget Manager, `/v1` REST + SSE Streaming API, Python SDK, Prometheus `/metrics`, Embedded SaaS Console, and Fixed-vs-Adaptive Benchmark.
- **External Providers**: HTTP adapters for OpenAI, Gemini, Anthropic, Groq, OpenRouter, Ollama, and Hugging Face are implemented and tested via mocked HTTP responses (`test_mocked_openai_adapter_normalization`); live upstream calls require setting provider API keys in `.env` or encrypted org provider connections.
- **Offline Sandbox Adaptations**: Documented in `docs/decisions/ADR-001-stack-and-sandbox-adaptations.md` (SQLite 3.40 local driver with PostgreSQL-compatible SQL migrations, in-memory TTL/rate-limit cache, custom DAG executor, and zero-dependency SaaS Web Console alongside the Next.js `apps/web/` scaffold).
