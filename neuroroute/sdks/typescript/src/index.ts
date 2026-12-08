/**
 * Official NeuroRoute TypeScript/JavaScript SDK
 */
export interface NeuroRouteOptions {
  apiKey: string;
  baseUrl?: string;
  timeoutMs?: number;
  maxRetries?: number;
}

export interface GenerateParams {
  prompt: string;
  system_prompt?: string;
  routing_mode?: "automatic" | "manual";
  model_category?: "small" | "medium" | "high" | "premium";
  model_id?: string;
  rag_enabled?: boolean;
  tools_enabled?: boolean;
  verification_enabled?: boolean;
  max_tokens?: number;
  temperature?: number;
  max_cost_usd?: number;
  idempotencyKey?: string;
}

export interface GenerateResponse {
  request_id: string;
  execution_id: string;
  status: string;
  output: string;
  model: {
    id: string;
    identifier: string;
    display_name: string;
    provider: string;
    category: string;
    selection_reason: string;
  };
  analysis: Record<string, unknown>;
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    estimated_cost_usd: number;
    latency_ms: number;
  };
  verification: Record<string, unknown> | null;
  citations: Array<Record<string, unknown>>;
  escalated: boolean;
  graph: { nodes: Array<Record<string, unknown>>; edges: Array<Record<string, unknown>> };
}

export class NeuroRouteError extends Error {
  statusCode: number;
  code: string;
  requestId: string;

  constructor(statusCode: number, code: string, message: string, requestId = "") {
    super(`[${statusCode} ${code}] ${message}`);
    this.name = "NeuroRouteError";
    this.statusCode = statusCode;
    this.code = code;
    this.requestId = requestId;
  }
}

export class NeuroRoute {
  private apiKey: string;
  private baseUrl: string;
  private timeoutMs: number;
  private maxRetries: number;

  constructor(options: NeuroRouteOptions) {
    if (!options.apiKey || !options.apiKey.startsWith("nr_live_")) {
      throw new Error("apiKey must start with 'nr_live_'.");
    }
    this.apiKey = options.apiKey;
    this.baseUrl = (options.baseUrl ?? "http://localhost:8000").replace(/\/+$/, "");
    this.timeoutMs = options.timeoutMs ?? 30000;
    this.maxRetries = options.maxRetries ?? 2;
  }

  async generate(params: GenerateParams): Promise<GenerateResponse> {
    if (!params.prompt || !params.prompt.trim()) {
      throw new Error("prompt must be a non-empty string.");
    }
    const { idempotencyKey, ...body } = params;
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      "X-API-Key": this.apiKey,
    };
    if (idempotencyKey) {
      headers["Idempotency-Key"] = idempotencyKey;
    }

    for (let attempt = 0; attempt <= this.maxRetries; attempt++) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), this.timeoutMs);
      try {
        const res = await fetch(`${this.baseUrl}/v1/inference`, {
          method: "POST",
          headers,
          body: JSON.stringify(body),
          signal: controller.signal,
        });
        clearTimeout(timer);

        if ((res.status === 429 || res.status >= 502) && attempt < this.maxRetries) {
          continue;
        }
        if (!res.ok) {
          const errBody = await res.json().catch(() => ({}));
          const err = errBody.error ?? {};
          throw new NeuroRouteError(
            res.status,
            err.code ?? "api_error",
            err.message ?? res.statusText,
            err.request_id ?? ""
          );
        }
        return (await res.json()) as GenerateResponse;
      } catch (err) {
        clearTimeout(timer);
        if (err instanceof NeuroRouteError) throw err;
        if (attempt >= this.maxRetries) {
          throw new NeuroRouteError(500, "network_error", String(err));
        }
      }
    }
    throw new NeuroRouteError(500, "retry_exhausted", "Exhausted retries");
  }
}
