"""Phase 1 Foundation tests: config, DB migrations, health endpoints, security headers."""
import sys
import unittest
from pathlib import Path

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from fastapi.testclient import TestClient
from app.core.config import Settings
from app.core.logging import redact_secrets
from app.main import create_app


class TestPhase1Foundation(unittest.TestCase):
    def setUp(self) -> None:
        settings = Settings(DATABASE_URL="sqlite:///:memory:", LOG_LEVEL="WARNING")
        self.app = create_app(settings)
        self.client = TestClient(self.app)

    def test_liveness_and_readiness(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

        r2 = self.client.get("/health/ready")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["status"], "ready")
        self.assertEqual(r2.json()["checks"]["database"], "ok")

        r3 = self.client.get("/v1/health")
        self.assertEqual(r3.status_code, 200)

    def test_security_headers_and_request_id(self) -> None:
        r = self.client.get("/health")
        self.assertTrue(r.headers.get("X-Request-ID", "").startswith("req_"))
        self.assertEqual(r.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(r.headers.get("X-Frame-Options"), "DENY")

    def test_migrations_created_expected_tables(self) -> None:
        rows = self.app.state.db.fetch_all(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
        )
        tables = {row["name"] for row in rows}
        expected = {
            "users",
            "refresh_tokens",
            "organizations",
            "organization_members",
            "projects",
            "api_keys",
            "provider_connections",
            "models",
            "model_capabilities",
            "model_pools",
            "routing_policies",
            "inference_requests",
            "executions",
            "execution_nodes",
            "execution_edges",
            "inference_responses",
            "usage_records",
            "evaluation_results",
            "knowledge_sources",
            "knowledge_documents",
            "knowledge_chunks",
            "tool_definitions",
            "tool_executions",
            "audit_logs",
            "notifications",
        }
        self.assertTrue(expected.issubset(tables), f"Missing tables: {expected - tables}")

    def test_log_secret_redaction(self) -> None:
        sample = "Using key nr_live_abcdef123456 and Bearer mySecretToken123"
        redacted = redact_secrets(sample)
        self.assertNotIn("nr_live_abcdef123456", redacted)
        self.assertNotIn("mySecretToken123", redacted)
        self.assertIn("[REDACTED]", redacted)


if __name__ == "__main__":
    unittest.main()
