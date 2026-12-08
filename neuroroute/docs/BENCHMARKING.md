# NeuroRoute Benchmarking Results (Fixed vs. Adaptive)

Executed via `scripts/benchmark_adaptive_vs_fixed.py` against the live `InferenceOrchestrator` on a 10-task suite (`simple_qa`, `classification`, `summarization`, `extraction`, `coding`, `math`, `research`, `document_analysis`, `creative`, `tool_calc`).

## Methodology & Scope

- **Fixed Baseline**: All 10 requests forced to `neuroroute-high-local` (`routing_mode="manual"`).
- **Adaptive NeuroRoute**: `routing_mode="automatic"` using `RequestAnalyzer`, `ComplexityEstimator`, `AdaptiveModelSelector`, and `DynamicGraphExecutor`.
- **Environment Note**: Executed using `LocalDeterministicProvider` tier simulation in an offline sandbox without live external LLM API keys.

## Measured Comparison

| Metric | Fixed High-Tier Baseline | Adaptive NeuroRoute | Delta |
|---|---:|---:|---:|
| Requests / Failures | 10 / 0 | 10 / 0 | 0 failures |
| Average Latency | 21.57 ms | 13.10 ms | -39.3% |
| Median Latency | 21.30 ms | 10.15 ms | -52.3% |
| P95 Latency | 21.62 ms | 21.40 ms | -1.0% |
| Total Estimated Cost | $0.001320 | $0.000682 | -48.3% |
| Total Tokens | 638 | 639 | +1 token |
| Model Distribution | `high`: 10 | `small`: 5, `medium`: 1, `high`: 4 | Tiered |
