"""Experimental benchmark comparing Fixed High-Tier Pipeline vs Adaptive NeuroRoute."""
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
API_DIR = ROOT / "apps" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from fastapi.testclient import TestClient
from app.core.config import Settings
from app.main import create_app

DATASET = [
    {"category": "simple_qa", "prompt": "What does HTTP 404 mean?"},
    {"category": "classification", "prompt": "Classify sentiment as positive or negative: Fast shipping and great build quality."},
    {"category": "summarization", "prompt": "Summarize: Adaptive routing sends simple prompts to small models and complex tasks to stronger models."},
    {"category": "extraction", "prompt": "Extract the organization and port from: NeuroRoute API listens on port 8000."},
    {"category": "coding", "prompt": "Write a Python function def binary_search(arr, target): with edge case handling."},
    {"category": "math", "prompt": "Calculate 128 * 16 + 512 / 4 and explain."},
    {"category": "research", "prompt": "Compare PostgreSQL vs SQLite trade-offs for: 1. Concurrency 2. Deployment 3. Scaling 4. Backups."},
    {"category": "document_analysis", "prompt": "Analyze this policy clause for security and compliance risks in multi-tenant SaaS."},
    {"category": "creative", "prompt": "Write a concise developer tagline for an AI inference router."},
    {"category": "tool_calc", "prompt": "Compute 450 * 12 + 3300 and verify the result."},
]


def run_benchmark() -> Dict[str, Any]:
    app = create_app(Settings(DATABASE_URL="sqlite:///:memory:", LOG_LEVEL="WARNING"))
    client = TestClient(app)
    reg = client.post(
        "/v1/auth/register",
        json={
            "email": "bench@neuroroute.ai",
            "password": "BenchPassword123!",
            "full_name": "Benchmark Runner",
            "organization_name": "BenchOrg",
        },
    ).json()
    headers = {"Authorization": f"Bearer {reg['access_token']}"}
    key = client.post(
        "/v1/api-keys",
        headers=headers,
        json={
            "organization_id": reg["default_organization"]["id"],
            "project_id": reg["default_project"]["id"],
            "name": "Bench Key",
        },
    ).json()["secret_key"]

    def _run_suite(mode: str, fixed_model_id: str | None = None) -> Dict[str, Any]:
        lats: List[float] = []
        costs: List[float] = []
        tokens: List[int] = []
        models_used: Dict[str, int] = {}
        failures = 0
        escalations = 0
        for item in DATASET:
            body: Dict[str, Any] = {"prompt": item["prompt"], "routing_mode": mode}
            if fixed_model_id:
                body["model_id"] = fixed_model_id
            r = client.post("/v1/inference", headers={"X-API-Key": key}, json=body)
            if r.status_code != 200:
                failures += 1
                continue
            d = r.json()
            lats.append(float(d["usage"]["latency_ms"]))
            costs.append(float(d["usage"]["estimated_cost_usd"]))
            tokens.append(int(d["usage"]["total_tokens"]))
            m_id = d["model"]["identifier"]
            models_used[m_id] = models_used.get(m_id, 0) + 1
            if d["escalated"]:
                escalations += 1

        sorted_l = sorted(lats)
        p95 = sorted_l[min(len(sorted_l) - 1, int(0.95 * (len(sorted_l) - 1)))] if sorted_l else 0.0
        return {
            "mode": mode,
            "requests": len(DATASET),
            "failures": failures,
            "avg_latency_ms": round(statistics.mean(lats), 2) if lats else 0.0,
            "median_latency_ms": round(statistics.median(lats), 2) if lats else 0.0,
            "p95_latency_ms": round(p95, 2),
            "total_cost_usd": round(sum(costs), 6),
            "total_tokens": sum(tokens),
            "escalation_rate": round(escalations / len(DATASET), 3),
            "model_distribution": models_used,
        }

    fixed = _run_suite("manual", fixed_model_id="neuroroute-high-local")
    adaptive = _run_suite("automatic")
    return {"fixed_baseline": fixed, "adaptive_neuroroute": adaptive}


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, indent=2))
