"""Phase 6 tests: Tenant-isolated RAG, Tool Security (SSRF & Sandbox), Multimodal, Verification, Escalation."""
import asyncio
import sys
import unittest
from pathlib import Path

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.core.config import Settings
from app.db.database import Database
from app.inference.escalation.controller import EscalationController
from app.inference.multimodal.router import MultimodalRouter
from app.inference.rag.service import RagService
from app.inference.tools.router import ToolRouter, is_safe_public_url, run_isolated_python
from app.inference.verification.evaluator import QualityEvaluator


class TestPhase6AdvancedCapabilities(unittest.TestCase):
    def setUp(self) -> None:
        self.db = Database(":memory:")
        self.db.run_migrations(API_DIR / "migrations")
        # Create 2 orgs & projects for tenant isolation test
        now = "2026-12-02T00:00:00Z"
        for uid, oid, pid in [("u1", "org1", "proj1"), ("u2", "org2", "proj2")]:
            self.db.execute(
                "INSERT INTO users (id, email, full_name, password_hash, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (uid, f"{uid}@test.ai", uid, "hash", now, now),
            )
            self.db.execute(
                "INSERT INTO organizations (id, name, slug, created_by, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (oid, oid, oid, uid, now, now),
            )
            self.db.execute(
                "INSERT INTO projects (id, organization_id, name, slug, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (pid, oid, pid, pid, now, now),
            )

    def test_rag_tenant_isolation(self) -> None:
        rag = RagService(self.db)
        src = rag.create_source("org1", "proj1", "Internal Runbook")
        rag.ingest_document(
            "org1",
            "proj1",
            src["id"],
            "runbook.txt",
            b"NeuroRoute uses PostgreSQL and Redis for multi-tenant orchestration and circuit breakers.",
        )

        hits_org1 = rag.retrieve("org1", "proj1", "How does NeuroRoute handle orchestration?")
        self.assertGreaterEqual(len(hits_org1), 1)
        self.assertEqual(hits_org1[0]["filename"], "runbook.txt")

        # Org 2 MUST NEVER see Org 1's chunks
        hits_org2 = rag.retrieve("org2", "proj2", "NeuroRoute PostgreSQL orchestration")
        self.assertEqual(hits_org2, [])

    def test_tool_router_calculator_ssrf_and_sandbox(self) -> None:
        router = ToolRouter()
        calc = asyncio.run(router.execute_tool("calculator", "Calculate 25 * 4 + 10"))
        self.assertEqual(calc["status"], "completed")
        self.assertEqual(calc["output"]["result"], 110.0)

        # SSRF blocks localhost & cloud metadata IP
        self.assertFalse(is_safe_public_url("http://127.0.0.1:8000/health"))
        self.assertFalse(is_safe_public_url("http://169.254.169.254/latest/meta-data/"))
        self.assertFalse(is_safe_public_url("file:///etc/passwd"))

        ssrf_res = asyncio.run(router.execute_tool("http_connector", "Fetch http://127.0.0.1:8000/secret"))
        self.assertEqual(ssrf_res["status"], "failed")
        self.assertIn("SSRF", ssrf_res["error"])

        # Isolated Python sandbox works for safe math and blocks os/subprocess
        ok_py = run_isolated_python("print(2 ** 10)")
        self.assertEqual(ok_py["returncode"], 0)
        self.assertEqual(ok_py["stdout"].strip(), "1024")
        with self.assertRaises(PermissionError):
            run_isolated_python("import os; print(os.listdir('.'))")

    def test_multimodal_validation_and_quality_evaluator(self) -> None:
        mm = MultimodalRouter()
        with self.assertRaises(ValueError):
            mm.validate_and_prepare("audio", {"model_identifier": "gpt-4o", "modalities": ["text", "image"]})

        ev = QualityEvaluator()
        res = ev.evaluate("What is DNS?", "DNS translates domain names to IP addresses.", rag_chunks=None, tool_results=None)
        self.assertIsNone(res["evidence_support"])
        self.assertIsNone(res["tool_validation"])
        self.assertTrue(res["passed"])

    def test_escalation_controller(self) -> None:
        ctrl = EscalationController()
        models = [
            {"id": "m1", "category": "small", "provider": "local", "is_enabled": 1, "quality_prior": 0.7},
            {"id": "m2", "category": "medium", "provider": "local", "is_enabled": 1, "quality_prior": 0.85},
            {"id": "m3", "category": "high", "provider": "local", "is_enabled": 1, "quality_prior": 0.92},
        ]
        next_m = ctrl.pick_escalation_candidate(models, models[0], lambda p: True)
        self.assertEqual(next_m["id"], "m2")


if __name__ == "__main__":
    unittest.main()
