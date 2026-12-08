"use client";
import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

interface InferenceResult {
  request_id: string;
  status: string;
  output: string;
  model?: { display_name?: string; identifier?: string; provider?: string };
  analysis?: { task_category?: string; complexity_score?: number };
  usage?: { total_tokens?: number; latency_ms?: number; estimated_cost_usd?: number };
}

export default function HomePage() {
  const [health, setHealth] = useState<string>("checking...");
  const [apiKey, setApiKey] = useState<string>("");
  const [prompt, setPrompt] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>("");
  const [result, setResult] = useState<InferenceResult | null>(null);

  useEffect(() => {
    apiFetch<{ status: string }>("/health")
      .then((d) => setHealth(d.status))
      .catch(() => setHealth("unreachable"));
  }, []);

  async function handleRun(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    if (!apiKey.trim() || !prompt.trim()) {
      setError("Both API key and prompt are required.");
      return;
    }
    setLoading(true);
    try {
      const res = await apiFetch<InferenceResult>("/v1/inference", {
        method: "POST",
        headers: { "X-API-Key": apiKey.trim() },
        body: JSON.stringify({ prompt: prompt.trim() }),
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto space-y-6">
      <header className="flex items-center justify-between border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">NeuroRoute</h1>
          <p className="text-sm text-slate-400">Adaptive AI Inference & Orchestration Platform</p>
        </div>
        <span className="text-xs px-3 py-1 rounded-full bg-slate-900 border border-slate-700">
          API: {health}
        </span>
      </header>

      <form onSubmit={handleRun} className="rounded-lg border border-slate-800 bg-slate-900/60 p-6 space-y-4">
        <h2 className="text-lg font-medium">Test NeuroRoute Inference</h2>
        <div>
          <label className="block text-xs text-slate-400 mb-1">Project API Key (nr_live_...)</label>
          <input
            type="password"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
            placeholder="Paste your nr_live_... key"
            className="w-full rounded bg-slate-950 border border-slate-800 px-3 py-2 text-sm"
          />
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1">Prompt</label>
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            rows={4}
            placeholder="Enter a prompt to test adaptive routing..."
            className="w-full rounded bg-slate-950 border border-slate-800 px-3 py-2 text-sm"
          />
        </div>
        {error && <p className="text-sm text-red-400">{error}</p>}
        <button
          type="submit"
          disabled={loading}
          className="px-4 py-2 rounded bg-indigo-600 hover:bg-indigo-500 text-sm font-medium disabled:opacity-50"
        >
          {loading ? "Running..." : "Send Test Request"}
        </button>
      </form>

      {result && (
        <section className="rounded-lg border border-slate-800 bg-slate-900/60 p-6 space-y-3">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Model: {result.model?.display_name || result.model?.identifier || "N/A"} ({result.model?.provider || "N/A"})</span>
            <span>Complexity: {result.analysis?.complexity_score ?? "N/A"}/10 • {result.usage?.latency_ms ?? "N/A"} ms</span>
          </div>
          <div className="whitespace-pre-wrap text-sm text-slate-100">{result.output}</div>
        </section>
      )}
    </main>
  );
}
