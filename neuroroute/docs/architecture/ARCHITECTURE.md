# NeuroRoute System Architecture

## High-Level Inference Workflow

```mermaid
flowchart TD
    A[Incoming Request] --> B[Auth & Rate Limit]
    B --> C[Request Analyzer]
    C --> D[Complexity Estimator 0-10]
    D --> E[Adaptive Model Selector]
    E --> F[Dynamic Graph Planner & Validator]
    F --> G{Parallel Wave DAG Executor}
    G --> H[RAG Retrieval]
    G --> I[Controlled Tool Router]
    G --> J[Multimodal Validator]
    H --> K[Model Execution + Fallback]
    I --> K
    J --> K
    K --> L[Independent Quality Evaluator]
    L -->|Passed| M[Response + Execution Metadata]
    L -->|Failed & Budget Allows| N[Escalation Controller]
    N --> K
    M --> O[DB Traces & Prometheus Telemetry]
```

## Module Boundaries (`apps/api/app/`)

- `api/v1/`: Versioned REST & SSE endpoints (`auth`, `organizations`, `projects`, `api_keys`, `models`, `routing`, `inference`, `operations`).
- `security/`: `scrypt` password hashing, HMAC-SHA256 JWTs, SHA-256 API key hashing, Fernet provider credential encryption, RBAC & tenant isolation dependencies.
- `inference/analyzer/`: Deterministic task classification (10 categories), modality/tool/RAG cues, and prompt-injection pattern detection.
- `inference/complexity/`: Hybrid 0–10 complexity scoring and band mapping (`small`, `medium`, `high`, `premium`).
- `inference/registry/` & `providers/`: `BaseModelProvider` interface, `CircuitBreaker`, 7 external HTTP adapters, `LocalDeterministicProvider`, and `ModelRegistryService`.
- `inference/selector/`: Multi-objective weighted model ranking (`quality`, `latency`, `cost`, `task_compatibility`, `availability`).
- `inference/planner/` & `executor/`: Typed DAG construction, Kahn's algorithm cycle/depth/node validation, and `asyncio` parallel wave execution.
- `inference/rag/`, `tools/`, `multimodal/`, `verification/`, `escalation/`, `budgets/`: Advanced orchestration capabilities.
