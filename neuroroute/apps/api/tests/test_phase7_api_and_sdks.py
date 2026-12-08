"""Phase 7 E2E REST API, Streaming, Operations, and Python SDK tests."""
import sys
import unittest
from pathlib import Path

API_DIR = Path(__file__).resolve().parent.parent
SDK_DIR = API_DIR.parent.parent / "sdks" / "python"
for p in (str(API_DIR), str(SDK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi.testclient import TestClient
from neuroroute import NeuroRoute, NeuroRouteError
from app.core.config import Settings
from app.main import create_app


class TestPhase7ApiAndSdks(unittest.TestCase):
    def setUp(self) -> None:
        settings = Settings(DATABASE_URL="sqlite:///:memory:", LOG_LEVEL="WARNING")
        self.app = create_app(settings)
        self.client = TestClient(self.app)
        reg = self.client.post(
            "/v1/auth/register",
            json={
                "email": "e2e@neuroroute.ai",
                "password": "StrongPassword123!",
                "full_name": "E2E User",
                "organization_name": "E2EOrg",
            },
        ).json()
        self.jwt_headers = {"Authorization": f"Bearer {reg['access_token']}"}
        self.org_id = reg["default_organization"]["id"]
        self.proj_id = reg["default_project"]["id"]
        key_resp = self.client.post(
            "/v1/api-keys",
            headers=self.jwt_headers,
            json={"organization_id": self.org_id, "project_id": self.proj_id, "name": "SDK Key"},
        ).json()
        self.api_key = key_resp["secret_key"]

    def test_full_inference_rag_tools_analytics_and_logs(self) -> None:
        # 1. Create knowledge source and upload document
        ks = self.client.post(
            "/v1/knowledge/sources",
            headers=self.jwt_headers,
            json={"organization_id": self.org_id, "project_id": self.proj_id, "name": "Docs"},
        )
        self.assertEqual(ks.status_code, 201)
        source_id = ks.json()["id"]

        up = self.client.post(
            "/v1/knowledge/upload",
            headers=self.jwt_headers,
            data={"organization_id": self.org_id, "project_id": self.proj_id, "source_id": source_id},
            files={"file": ("arch.txt", b"NeuroRoute uses a dynamic DAG executor and circuit breakers.", "text/plain")},
        )
        self.assertEqual(up.status_code, 201)

        # 2. Run inference with API key (RAG + calculator tool + verification)
        inf = self.client.post(
            "/v1/inference",
            headers={"X-API-Key": self.api_key, "Idempotency-Key": "idem-001"},
            json={
                "prompt": "According to our docs, how does NeuroRoute execute graphs, and calculate 15 * 4?",
                "rag_enabled": True,
                "tools_enabled": True,
                "verification_enabled": True,
            },
        )
        self.assertEqual(inf.status_code, 200, inf.text)
        data = inf.json()
        self.assertEqual(data["status"], "completed")
        self.assertGreaterEqual(len(data["citations"]), 1)
        self.assertIsNotNone(data["verification"])
        node_keys = {n["node_key"] for n in data["graph"]["nodes"]}
        self.assertIn("rag_retrieval", node_keys)
        self.assertIn("tool_execution", node_keys)
        self.assertIn("verification", node_keys)

        # Idempotency check returns same request_id
        inf_dup = self.client.post(
            "/v1/inference",
            headers={"X-API-Key": self.api_key, "Idempotency-Key": "idem-001"},
            json={"prompt": "ignored"},
        )
        self.assertEqual(inf_dup.status_code, 200)
        self.assertEqual(inf_dup.json()["request_id"], data["request_id"])

        # 3. Execution graph endpoint
        g = self.client.get(
            f"/v1/executions/{data['execution_id']}/graph",
            headers=self.jwt_headers,
        )
        self.assertEqual(g.status_code, 200)
        self.assertGreaterEqual(len(g.json()["nodes"]), 6)

        # 4. Analytics overview reflects real recorded metrics
        ov = self.client.get(
            f"/v1/analytics/overview?organization_id={self.org_id}&project_id={self.proj_id}",
            headers=self.jwt_headers,
        )
        self.assertEqual(ov.status_code, 200)
        self.assertEqual(ov.json()["total_requests"], 1)
        self.assertGreater(ov.json()["total_tokens"], 0)

        # 5. Logs endpoint
        logs = self.client.get(
            f"/v1/logs?organization_id={self.org_id}&project_id={self.proj_id}",
            headers=self.jwt_headers,
        )
        self.assertEqual(logs.status_code, 200)
        self.assertEqual(logs.json()["total"], 1)

    def test_streaming_and_python_sdk(self) -> None:
        # Test SSE streaming
        r = self.client.post(
            "/v1/inference/stream",
            headers={"X-API-Key": self.api_key},
            json={"prompt": "What is TLS?"},
        )
        self.assertEqual(r.status_code, 200)
        self.assertIn("event: delta", r.text)
        self.assertIn("event: done", r.text)

        # Test Python SDK using TestClient as httpx.Client
        sdk = NeuroRoute(api_key=self.api_key, client=self.client)
        res = sdk.generate(prompt="Explain transformer attention briefly.")
        self.assertEqual(res.status, "completed")
        self.assertTrue(res.output)
        self.assertGreater(res.usage["total_tokens"], 0)

        # Error handling in SDK
        bad_sdk = NeuroRoute(api_key="nr_live_invalid_key_123456", client=self.client)
        with self.assertRaises(NeuroRouteError) as ctx:
            bad_sdk.generate(prompt="Hello")
        self.assertEqual(ctx.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
