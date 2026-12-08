# NeuroRoute Deployment Guide

## Local Development (Docker Compose)

```bash
cp .env.example .env
docker compose up --build
```

## Production Requirements

Docker Compose is intended for local development only. Production deployments require:
1. **TLS Termination** via a reverse proxy / load balancer (HTTPS only).
2. **Secret Management** (AWS Secrets Manager / GCP Secret Manager / Vault) for `JWT_SECRET_KEY`, `CREDENTIALS_MASTER_KEY`, and database credentials.
3. **Managed PostgreSQL & Redis** with automated encrypted backups and point-in-time recovery.
4. **Horizontal Scaling** behind health probes (`/health` and `/health/ready`) and Prometheus scraping (`/metrics`).
