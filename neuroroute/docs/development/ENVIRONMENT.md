# Environment Variables

See `.env.example` for the complete template:
- `DATABASE_URL`: `sqlite:///./neuroroute_data/neuroroute.db` (local) or `postgresql://...` (production).
- `REDIS_URL`: `memory://` (local) or `redis://redis:6379/0` (Docker/production).
- `JWT_SECRET_KEY`: HMAC-SHA256 signing secret (override in production).
- `CREDENTIALS_MASTER_KEY`: Master key for Fernet encryption of per-org provider API keys.
- `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_BASE_URL`, `HUGGINGFACE_API_KEY`: Optional provider credentials.
