"""Phase 12 tests: Automatic RAG Decision Engine, Provider Context Injection, and Playground Details."""
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from fastapi.testclient import TestClient
from app.core.config import Settings
from app.main import create_app


class TestPhase12RagDecisionAndInference(unittest.TestCase):
    def setUp(self) -> None:
        settings = Settings(DATABASE_URL="sqlite:///:memory:", LOG_LEVEL="WARNING")
        self.app = create_app(settings)
        self.client = TestClient(self.app)
        reg = self.client.post(
            "/v1/auth/register",
            json={
                "email": "ragauto@neuroroute.ai",
                "password": "StrongPassword123!",
                "full_name": "Rag Auto",
                "organization_name": "RagOrg",
            },
        ).json()
        self.jwt_headers = {"Authorization": f"Bearer {reg['access_token']}"}
        self.org_id = reg["default_organization"]["id"]
        self.proj_id = reg["default_project"]["id"]
        self.api_key = self.client.post(
            "/v1/api-keys",
            headers=self.jwt_headers,
            json={"organization_id": self.org_id, "project_id": self.proj_id, "name": "AutoRAG Key"},
        ).json()["secret_key"]

    def test_automatic_rag_semantic_trigger_and_skip(self) -> None:
        # Add project knowledge without using explicit 'according to our docs' in prompt
        self.client.post(
            "/v1/knowledge/text",
            headers=self.jwt_headers,
            json={
                "organization_id": self.org_id,
                "project_id": self.proj_id,
                "title": "Helios Deployment Spec",
                "text": "Helios Cluster runs on port 9443 with mutual TLS and automatic canary rollbacks.",
            },
        )

        # 1. Semantic match automatically triggers RAG even when rag_enabled is omitted
        r_hit = self.client.post(
            "/v1/inference",
            headers={"X-API-Key": self.api_key},
            json={"prompt": "Which port does Helios Cluster use for mutual TLS?"},
        )
        self.assertEqual(r_hit.status_code, 200, r_hit.text)
        hit = r_hit.json()
        self.assertTrue(hit["rag_decision"]["used"])
        self.assertEqual(hit["rag_decision"]["mode"], "auto_semantic")
        self.assertGreaterEqual(len(hit["citations"]), 1)
        node_keys = {n["node_key"] for n in hit["graph"]["nodes"]}
        self.assertIn("rag_retrieval", node_keys)
        self.assertNotIn("[neuroroute-", hit["output"])

        # 2. Unrelated simple prompt automatically skips RAG
        r_skip = self.client.post(
            "/v1/inference",
            headers={"X-API-Key": self.api_key},
            json={"prompt": "What is the capital of Brazil?"},
        )
        self.assertEqual(r_skip.status_code, 200)
        skip = r_skip.json()
        self.assertFalse(skip["rag_decision"]["used"])
        self.assertEqual(skip["rag_decision"]["mode"], "auto_skipped")
        self.assertEqual(skip["citations"], [])
        self.assertNotIn("rag_retrieval", {n["node_key"] for n in skip["graph"]["nodes"]})

    def test_rag_context_injected_into_external_provider_prompt(self) -> None:
        self.client.post(
            "/v1/knowledge/text",
            headers=self.jwt_headers,
            json={
                "organization_id": self.org_id,
                "project_id": self.proj_id,
                "title": "Billing Policy",
                "text": "Enterprise invoices are settled on the 15th of each month via ACH.",
            },
        )
        self.client.post(
            "/v1/providers/connections",
            headers=self.jwt_headers,
            json={
                "organization_id": self.org_id,
                "provider": "openai",
                "display_name": "OpenAI",
                "api_key": "sk-mocked-openai-key-123456",
            },
        )

        captured_payloads = []

        class FakeResp:
            status_code = 200
            text = ""

            def json(self):
                return {
                    "choices": [{"message": {"content": "Invoices are settled on the 15th via ACH."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
                }

        async def fake_post(self_client, url, headers=None, json=None):
            captured_payloads.append(json)
            return FakeResp()

        with patch("httpx.AsyncClient.post", new=fake_post):
            res = self.client.post(
                "/v1/inference",
                headers={"X-API-Key": self.api_key},
                json={
                    "prompt": "When are enterprise invoices settled?",
                    "routing_mode": "manual",
                    "model_id": "gpt-4o-mini",
                    "rag_enabled": True,
                },
            )
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json()["output"], "Invoices are settled on the 15th via ACH.")
        self.assertEqual(len(captured_payloads), 1)
        messages = captured_payloads[0]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("15th of each month", messages[0]["content"])

    def test_playground_displays_rag_decision_controls(self) -> None:
        html = self.client.get("/console").text
        self.assertIn("RAG Decision", html)
        self.assertIn("RAG Reason", html)
        self.assertIn('<option value="auto" selected>Auto</option>', html)


if __name__ == "__main__":
    unittest.main()
