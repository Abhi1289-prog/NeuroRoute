# Contributing to NeuroRoute

1. Inspect existing modules and `docs/decisions/` before making architectural changes.
2. Keep provider adapters independent under `apps/api/app/inference/providers/`.
3. Add SQL migrations sequentially under `apps/api/migrations/` (`002_*.sql`, etc.) rather than mutating applied migrations.
4. Never commit `.env` files, real API keys, or plaintext credentials.
5. Run the full test suite before submitting changes:
   ```bash
   cd apps/api && python3 -m unittest discover -s tests -p "test_phase*.py" -v
   ```
