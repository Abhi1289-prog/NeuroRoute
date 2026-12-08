"""Phase 9 Telemetry, Console UI, and Benchmark tests."""
import sys
import unittest
from pathlib import Path

API_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = API_DIR.parent.parent / "scripts"
for p in (str(API_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi.testclient import TestClient
from app.core.config import Settings
from app.main import create_app
from benchmark_adaptive_vs_fixed import run_benchmark


class TestPhase9TelemetryAndBenchmark(unittest.TestCase):
    def test_console_and_prometheus_metrics(self) -> None:
        app = create_app(Settings(DATABASE_URL="sqlite:///:memory:", LOG_LEVEL="WARNING"))
        client = TestClient(app)

        ui = client.get("/console")
        self.assertEqual(ui.status_code, 200)
        self.assertIn("NeuroRoute", ui.text)

        m = client.get("/metrics")
        self.assertEqual(m.status_code, 200)
        self.assertIn("neuroroute_executions_total", m.text)

    def test_benchmark_fixed_vs_adaptive(self) -> None:
        res = run_benchmark()
        fixed = res["fixed_baseline"]
        adaptive = res["adaptive_neuroroute"]
        self.assertEqual(fixed["failures"], 0)
        self.assertEqual(adaptive["failures"], 0)
        # Adaptive should distribute across multiple models and cost less than fixed high-tier
        self.assertGreaterEqual(len(adaptive["model_distribution"]), 2)
        self.assertLess(adaptive["total_cost_usd"], fixed["total_cost_usd"])


if __name__ == "__main__":
    unittest.main()
