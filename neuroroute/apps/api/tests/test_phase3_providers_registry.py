"""Phase 3 Model Registry, Provider Adapters, Circuit Breaker, and Fallback tests."""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from fastapi.testclient import TestClient
from app.core.config import Settings
from app.inference.providers.adapters import build_provider_adapter
from app.inference.providers.base import CircuitBreaker, ProviderRequest
from app.inference.registry.service import ModelRegistryService
from app.main import create_app


class TestPhase3ProvidersAndRegistry(unittest.TestCase):
    def setUp(self) -> None:
        settings = Settings(DATABASE_URL="sqlite:///:memory:", LOG_LEVEL="WARNING")
        self.app = create_app(settings)
        self.client = TestClient(self.app)
        reg = self.client.post(
            "/v1/auth/register",
            json={
                "email": "dev@neuroroute.ai",
                "password": "StrongPassword123!",
                "full_name": "Dev User",
                "organization_name": "NeuroOrg",
            },
        ).json()
        self.headers = {"Authorization": f"Bearer {reg['access_token']}"}
        self.org_id = reg["default_organization"]["id"]

    def test_seeded_models_and_crud(self) -> None:
        r = self.client.get(f"/v1/models?organization_id={self.org_id}", headers=self.headers)
        self.assertEqual(r.status_code, 200)
        self.assertGreaterEqual(r.json()["total"], 10)

        created = self.client.post(
            "/v1/models",
            headers=self.headers,
            json={
                "organization_id": self.org_id,
                "provider": "local",
                "model_identifier": "custom-local-v1",
                "display_name": "Custom Local v1",
                "category": "medium",
                "capabilities": ["text", "coding"],
                "modalities": ["text"],
            },
        )
        self.assertEqual(created.status_code, 201)
        mid = created.json()["id"]

        patched = self.client.patch(
            f"/v1/models/{mid}",
            headers=self.headers,
            json={"is_enabled": False},
        )
        self.assertEqual(patched.status_code, 200)
        self.assertEqual(patched.json()["is_enabled"], 0)

    def test_provider_connection_encryption_and_redaction(self) -> None:
        r = self.client.post(
            "/v1/providers/connections",
            headers=self.headers,
            json={
                "organization_id": self.org_id,
                "provider": "openai",
                "display_name": "Primary OpenAI",
                "api_key": "sk-test-secret-key-123456",
            },
        )
        self.assertEqual(r.status_code, 201)
        self.assertTrue(r.json()["has_credentials"])

        listed = self.client.get(
            f"/v1/providers/connections?organization_id={self.org_id}",
            headers=self.headers,
        )
        self.assertEqual(listed.status_code, 200)
        self.assertNotIn("sk-test-secret-key-123456", listed.text)

        svc = ModelRegistryService(
            self.app.state.db, self.app.state.settings, self.app.state.circuit_breaker
        )
        key, _ = svc.resolve_provider_credentials(self.org_id, "openai")
        self.assertEqual(key, "sk-test-secret-key-123456")

    def test_circuit_breaker_and_fallback(self) -> None:
        cb = CircuitBreaker(failure_threshold=2, recovery_seconds=60.0)
        self.assertTrue(cb.allow_request("openai:gpt-4o"))
        cb.record_failure("openai:gpt-4o")
        self.assertEqual(cb.status("openai:gpt-4o"), "closed")
        cb.record_failure("openai:gpt-4o")
        self.assertEqual(cb.status("openai:gpt-4o"), "open")
        self.assertFalse(cb.allow_request("openai:gpt-4o"))

        svc = ModelRegistryService(self.app.state.db, self.app.state.settings, cb)
        candidates = [
            {"provider": "openai", "model_identifier": "gpt-4o", "input_cost_per_1k": 0.0025, "output_cost_per_1k": 0.01},
            {"provider": "local", "model_identifier": "neuroroute-medium-local", "input_cost_per_1k": 0.0004, "output_cost_per_1k": 0.0008},
        ]
        resp, chosen, errs = asyncio.run(
            svc.execute_with_fallback(self.org_id, candidates, "Explain microservices")
        )
        self.assertEqual(chosen["provider"], "local")
        self.assertTrue(len(errs) >= 1)
        self.assertIn("neuroroute-medium-local", resp.output_text)

    def test_mocked_openai_adapter_normalization(self) -> None:
        adapter = build_provider_adapter("openai", api_key="sk-mock")

        class FakeResp:
            status_code = 200
            text = ""

            def json(self):
                return {
                    "choices": [{"message": {"content": "Mocked OpenAI reply"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }

        with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=FakeResp())):
            res = asyncio.run(
                adapter.generate(
                    ProviderRequest(
                        prompt="Hello",
                        model_identifier="gpt-4o-mini",
                        metadata={"input_cost_per_1k": 0.00015, "output_cost_per_1k": 0.0006},
                    )
                )
            )
        self.assertEqual(res.output_text, "Mocked OpenAI reply")
        self.assertEqual(res.total_tokens, 15)
        self.assertEqual(res.provider, "openai")


if __name__ == "__main__":
    unittest.main()
