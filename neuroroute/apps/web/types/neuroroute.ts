export type RouteMode = "automatic" | "manual";
export type ModelCategory = "small" | "medium" | "high" | "premium";

export interface OverviewMetrics {
  total_requests: number;
  successful_requests: number;
  failed_requests: number;
  average_latency_ms: number;
  p95_latency_ms: number;
  total_tokens: number;
  estimated_cost_usd: number;
  average_evaluation_score: number | null;
  escalation_rate: number;
}

export interface ExecutionNode {
  node_key: string;
  node_type: string;
  label: string;
  status: "pending" | "running" | "completed" | "failed" | "skipped";
  latency_ms: number;
  output?: Record<string, unknown>;
  error_message?: string;
}

export interface ExecutionEdge {
  source: string;
  target: string;
  condition?: string;
}
