# NeuroRoute Security Architecture

## Implemented Controls

1. **Password Hashing**: `hashlib.scrypt` (`N=16384, r=8, p=1`) with per-user 16-byte random salt and constant-time `hmac.compare_digest`.
2. **Session & Token Security**: Short-lived HMAC-SHA256 JWT access tokens + rotating refresh tokens (stored as SHA-256 hashes in `refresh_tokens`; replay of a rotated token returns `401`).
3. **API Key Security**: Generated with `secrets.token_urlsafe(32)` (`nr_live_` prefix), shown once on creation/rotation, stored solely as SHA-256 hashes, with per-key sliding-window rate limiting and instant revocation.
4. **Tenant Isolation & RBAC**: Every organization/project resource enforces `assert_org_role` (`owner`, `admin`, `developer`, `viewer`) and `organization_id`/`project_id` scoping, including RAG chunk queries.
5. **Provider Credential Encryption**: Per-organization provider API keys are encrypted at rest with `cryptography.fernet.Fernet` derived from `CREDENTIALS_MASTER_KEY` and never returned in API responses.
6. **Tool Execution Isolation & SSRF Protection**:
   - `calculator` uses an AST allowlist (never `eval()`).
   - `python_sandbox` executes in `python3 -I` isolated subprocesses with blocked `os`/`subprocess`/`socket`/`open`/`eval` checks and strict timeouts.
   - `http_connector` blocks `localhost`, loopback, private RFC1918, and link-local/metadata IPs (`169.254.0.0/16`).
7. **Logging & PII Redaction**: Structured JSON logs redact `nr_live_`, `sk-`, `AIza`, and `Bearer` tokens; project `redact_pii` masks emails and phone numbers in `/v1/logs`.

## Known Limitations

- Production deployments must override default `JWT_SECRET_KEY` and `CREDENTIALS_MASTER_KEY` via a secret manager and terminate TLS at a reverse proxy.
- Single-instance `InMemoryCache` rate limiting should be backed by Redis (`REDIS_URL`) in multi-replica deployments.
