"""Prometheus exposition metrics derived from real database records (no prompt content exposed)."""
from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

router = APIRouter(tags=["Observability"])


@router.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics(request: Request):
    db = request.app.state.db
    rows = db.fetch_all(
        """
        SELECT status, selected_provider, COUNT(*) AS cnt,
               SUM(total_tokens) AS tokens,
               SUM(estimated_cost_usd) AS cost_usd,
               AVG(total_latency_ms) AS avg_lat,
               SUM(escalated) AS escalations
        FROM executions
        GROUP BY status, selected_provider
        """
    )
    lines = [
        "# HELP neuroroute_executions_total Total inference executions by status and provider",
        "# TYPE neuroroute_executions_total counter",
    ]
    total_tokens = 0
    total_cost = 0.0
    total_esc = 0
    for r in rows:
        prov = r["selected_provider"] or "unknown"
        st = r["status"] or "unknown"
        lines.append(f'neuroroute_executions_total{{provider="{prov}",status="{st}"}} {int(r["cnt"])}')
        total_tokens += int(r["tokens"] or 0)
        total_cost += float(r["cost_usd"] or 0.0)
        total_esc += int(r["escalations"] or 0)

    lines.extend([
        "# HELP neuroroute_tokens_total Total tokens consumed across all executions",
        "# TYPE neuroroute_tokens_total counter",
        f"neuroroute_tokens_total {total_tokens}",
        "# HELP neuroroute_estimated_cost_usd_total Total estimated inference cost in USD",
        "# TYPE neuroroute_estimated_cost_usd_total counter",
        f"neuroroute_estimated_cost_usd_total {round(total_cost, 6)}",
        "# HELP neuroroute_escalations_total Total escalated executions",
        "# TYPE neuroroute_escalations_total counter",
        f"neuroroute_escalations_total {total_esc}",
    ])
    return "\n".join(lines) + "\n"
