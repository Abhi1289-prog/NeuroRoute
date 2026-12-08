"""Phase 11 Enhancement tests: Knowledge Long-Text, API Key Validation, Playground & Integration Demo."""
import sys
import unittest
from pathlib import Path

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from fastapi.testclient import TestClient
from app.core.config import Settings
from app.inference.rag.service import MAX_LONG_TEXT_CHARS
from app.main import create_app


class TestPhase11Enhancements(unittest.TestCase):
    def setUp(self) -> None:
        settings = Settings(DATABASE_URL="sqlite:///:memory:", LOG_LEVEL="WARNING")
        self.app = create_app(settings)
        self.client = TestClient(self.app)

        reg_a = self.client.post(
            "/v1/auth/register",
            json={
                "email": "alpha@neuroroute.ai",
                "password": "StrongPassword123!",
                "full_name": "Alpha Dev",
                "organization_name": "AlphaOrg",
            },
        ).json()
        self.headers_a = {"Authorization": f"Bearer {reg_a['access_token']}"}
        self.org_a = reg_a["default_organization"]["id"]
        self.proj_a = reg_a["default_project"]["id"]

        reg_b = self.client.post(
            "/v1/auth/register",
            json={
                "email": "beta@neuroroute.ai",
                "password": "StrongPassword123!",
                "full_name": "Beta Dev",
                "organization_name": "BetaOrg",
            },
        ).json()
        self.headers_b = {"Authorization": f"Bearer {reg_b['access_token']}"}
        self.org_b = reg_b["default_organization"]["id"]
        self.proj_b = reg_b["default_project"]["id"]

    def test_knowledge_long_text_lifecycle_and_isolation(self) -> None:
        # 1. Empty text rejected
        bad = self.client.post(
            "/v1/knowledge/text",
            headers=self.headers_a,
            json={
                "organization_id": self.org_a,
                "project_id": self.proj_a,
                "title": "Empty",
                "text": "   ",
            },
        )
        self.assertEqual(bad.status_code, 400)

        # 2. Oversized text rejected
        big = self.client.post(
            "/v1/knowledge/text",
            headers=self.headers_a,
            json={
                "organization_id": self.org_a,
                "project_id": self.proj_a,
                "title": "Too Big",
                "text": "a" * (MAX_LONG_TEXT_CHARS + 10),
            },
        )
        self.assertEqual(big.status_code, 413)

        # 3. Valid multi-paragraph long text ingestion
        long_text = (
            "NeuroRoute Circuit Breakers isolate failing LLM providers after consecutive errors.\n\n"
            "When a provider circuit opens, the ModelRegistryService automatically routes to fallback models."
        )
        created = self.client.post(
            "/v1/knowledge/text",
            headers=self.headers_a,
            json={
                "organization_id": self.org_a,
                "project_id": self.proj_a,
                "title": "Resilience Guide",
                "description": "Circuit breaker behavior",
                "text": long_text,
            },
        )
        self.assertEqual(created.status_code, 201, created.text)
        doc = created.json()
        self.assertEqual(doc["status"], "completed")
        self.assertGreaterEqual(doc["chunk_count"], 1)
        self.assertGreater(doc["word_count"], 10)
        doc_id = doc["id"]

        # 4. List documents for Org A vs Org B isolation
        list_a = self.client.get(
            f"/v1/knowledge/documents?organization_id={self.org_a}&project_id={self.proj_a}",
            headers=self.headers_a,
        )
        self.assertEqual(list_a.status_code, 200)
        self.assertEqual(list_a.json()["total"], 1)

        # Org B cannot update or delete Org A's document
        self.assertEqual(
            self.client.patch(
                f"/v1/knowledge/documents/{doc_id}",
                headers=self.headers_b,
                json={"text": "Tampered"},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.delete(
                f"/v1/knowledge/documents/{doc_id}",
                headers=self.headers_b,
            ).status_code,
            403,
        )

        # 5. Update long text replaces old chunks and re-indexes
        updated = self.client.patch(
            f"/v1/knowledge/documents/{doc_id}",
            headers=self.headers_a,
            json={
                "title": "Updated Resilience Guide",
                "text": "QuantumRouting uses adaptive latency budgets and strict tenant isolation.",
            },
        )
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json()["status"], "completed")

        # 6. Reprocess succeeds
        reproc = self.client.post(
            f"/v1/knowledge/documents/{doc_id}/reprocess",
            headers=self.headers_a,
        )
        self.assertEqual(reproc.status_code, 200)
        self.assertEqual(reproc.json()["status"], "completed")

        # 7. RAG inference retrieves updated knowledge for Org A, not Org B
        key_a = self.client.post(
            "/v1/api-keys",
            headers=self.headers_a,
            json={"organization_id": self.org_a, "project_id": self.proj_a, "name": "Key A"},
        ).json()["secret_key"]
        key_b = self.client.post(
            "/v1/api-keys",
            headers=self.headers_b,
            json={"organization_id": self.org_b, "project_id": self.proj_b, "name": "Key B"},
        ).json()["secret_key"]

        inf_a = self.client.post(
            "/v1/inference",
            headers={"X-API-Key": key_a},
            json={"prompt": "What does QuantumRouting use?", "rag_enabled": True},
        )
        self.assertEqual(inf_a.status_code, 200)
        self.assertGreaterEqual(len(inf_a.json()["citations"]), 1)

        inf_b = self.client.post(
            "/v1/inference",
            headers={"X-API-Key": key_b},
            json={"prompt": "What does QuantumRouting use?", "rag_enabled": True},
        )
        self.assertEqual(inf_b.status_code, 200)
        self.assertEqual(inf_b.json()["citations"], [])

        # 8. Delete removes document & chunks
        deleted = self.client.delete(
            f"/v1/knowledge/documents/{doc_id}",
            headers=self.headers_a,
        )
        self.assertEqual(deleted.status_code, 200)
        after_del = self.client.get(
            f"/v1/knowledge/documents?organization_id={self.org_a}&project_id={self.proj_a}",
            headers=self.headers_a,
        )
        self.assertEqual(after_del.json()["total"], 0)

    def test_api_key_validation_states_and_rate_limit(self) -> None:
        created = self.client.post(
            "/v1/api-keys",
            headers=self.headers_a,
            json={
                "organization_id": self.org_a,
                "project_id": self.proj_a,
                "name": "Limited Key",
                "rate_limit_per_minute": 2,
            },
        ).json()
        key_id = created["id"]
        secret = created["secret_key"]

        # Valid
        ok = self.client.post(
            "/v1/api-keys/test",
            json={"api_key": secret, "project_id": self.proj_a},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertTrue(ok.json()["success"])
        self.assertEqual(ok.json()["status"], "valid")

        # Wrong project -> unauthorized
        wrong_proj = self.client.post(
            "/v1/api-keys/test",
            json={"api_key": secret, "project_id": self.proj_b},
        )
        self.assertFalse(wrong_proj.json()["success"])
        self.assertEqual(wrong_proj.json()["status"], "unauthorized")

        # 2nd valid call hits limit=2, 3rd call -> rate_limited
        self.client.post("/v1/api-keys/test", json={"api_key": secret})
        limited = self.client.post("/v1/api-keys/test", json={"api_key": secret})
        self.assertFalse(limited.json()["success"])
        self.assertEqual(limited.json()["status"], "rate_limited")

        # Invalid key
        inv = self.client.post("/v1/api-keys/test", json={"api_key": "nr_live_nonexistent_12345"})
        self.assertFalse(inv.json()["success"])
        self.assertEqual(inv.json()["status"], "invalid")

        # Revoked key
        self.client.delete(f"/v1/api-keys/{key_id}", headers=self.headers_a)
        rev = self.client.post("/v1/api-keys/test", json={"api_key": secret})
        self.assertFalse(rev.json()["success"])
        self.assertEqual(rev.json()["status"], "revoked")

    def test_console_ui_contains_enhanced_sections(self) -> None:
        html = self.client.get("/console").text
        for marker in (
            "Add Long Text",
            "Upload Documents",
            "Execution Details",
            "View Raw JSON",
            "Test API Key Connection",
            "Integration Demo",
            "Guided Integration Sequence",
            "codeTab-python",
            "codeTab-typescript",
            "codeTab-curl",
        ):
            self.assertIn(marker, html)


    def test_quick_test_runner_route(self) -> None:
        r = self.client.get("/test")
        self.assertEqual(r.status_code, 200)
        self.assertIn("NeuroRoute — Project Test Input", r.text)
        self.assertIn("Run Test Inference", r.text)

if __name__ == "__main__":
    unittest.main()
