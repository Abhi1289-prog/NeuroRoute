# NeuroRoute Database Design

Schema migration: `apps/api/migrations/001_initial_schema.sql` (25 tables).

## Core Entity Relationships

```mermaid
erDiagram
    users ||--o{ organization_members : belongs_to
    organizations ||--o{ organization_members : has
    organizations ||--o{ projects : owns
    projects ||--o{ api_keys : scopes
    projects ||--o{ routing_policies : configures
    projects ||--o{ inference_requests : receives
    inference_requests ||--|| executions : runs
    executions ||--o{ execution_nodes : traces
    executions ||--o{ execution_edges : connects
    executions ||--o| inference_responses : produces
    executions ||--o{ usage_records : bills
    executions ||--o{ evaluation_results : scores
    projects ||--o{ knowledge_sources : owns
    knowledge_sources ||--o{ knowledge_documents : contains
    knowledge_documents ||--o{ knowledge_chunks : splits
```
