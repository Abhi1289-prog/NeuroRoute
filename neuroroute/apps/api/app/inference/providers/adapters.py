"""Provider-independent LLM adapters for OpenAI, Gemini, Anthropic, Groq, OpenRouter, Ollama, HuggingFace, and Local."""
import asyncio
import json
import re
import time
from typing import Any, AsyncIterator, Dict, Optional

import httpx

from app.inference.providers.base import (
    BaseModelProvider,
    ProviderCapabilities,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    ProviderStreamChunk,
)


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


class _HttpProviderMixin:
    provider_name: str = "http"

    def estimate_cost(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        input_cost_per_1k: float,
        output_cost_per_1k: float,
    ) -> float:
        return round(
            (prompt_tokens / 1000.0) * input_cost_per_1k
            + (completion_tokens / 1000.0) * output_cost_per_1k,
            8,
        )


class OpenAICompatibleProvider(_HttpProviderMixin, BaseModelProvider):
    """Shared adapter for OpenAI, Groq, and OpenRouter Chat Completions APIs."""

    def __init__(
        self,
        provider_name: str,
        api_key: str,
        base_url: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.provider_name = provider_name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.extra_headers = extra_headers or {}

    def _headers(self) -> Dict[str, str]:
        if not self.api_key:
            raise ProviderError(
                self.provider_name,
                f"Missing API key for provider '{self.provider_name}'.",
                retryable=False,
            )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self.extra_headers)
        return headers

    async def generate(self, req: ProviderRequest) -> ProviderResponse:
        t0 = time.perf_counter()
        messages = []
        if req.system_prompt:
            messages.append({"role": "system", "content": req.system_prompt})
        messages.append({"role": "user", "content": req.prompt})

        payload = {
            "model": req.model_identifier,
            "messages": messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
        }
        try:
            async with httpx.AsyncClient(timeout=req.timeout_seconds) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise ProviderError(self.provider_name, f"Request timed out: {exc}", retryable=True)
        except httpx.HTTPError as exc:
            raise ProviderError(self.provider_name, f"Network error: {exc}", retryable=True)

        if resp.status_code == 429 or resp.status_code >= 500:
            raise ProviderError(
                self.provider_name,
                f"Upstream HTTP {resp.status_code}: {resp.text[:200]}",
                retryable=True,
            )
        if resp.status_code >= 400:
            raise ProviderError(
                self.provider_name,
                f"Upstream HTTP {resp.status_code}: {resp.text[:200]}",
                retryable=False,
            )

        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        output_text = (choice.get("message") or {}).get("content", "")
        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or _approx_tokens(req.prompt))
        c_tok = int(usage.get("completion_tokens") or _approx_tokens(output_text))
        t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        in_cost = float(req.metadata.get("input_cost_per_1k", 0.0))
        out_cost = float(req.metadata.get("output_cost_per_1k", 0.0))
        return ProviderResponse(
            output_text=output_text,
            model_identifier=req.model_identifier,
            provider=self.provider_name,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            latency_ms=latency_ms,
            cost_usd=self.estimate_cost(p_tok, c_tok, in_cost, out_cost),
            cost_is_approximate=(in_cost == 0.0 and out_cost == 0.0),
            raw_finish_reason=choice.get("finish_reason") or "stop",
        )

    async def stream(self, req: ProviderRequest) -> AsyncIterator[ProviderStreamChunk]:
        res = await self.generate(req)
        words = res.output_text.split(" ")
        for idx, word in enumerate(words):
            suffix = " " if idx < len(words) - 1 else ""
            yield ProviderStreamChunk(delta=word + suffix, done=False)
        yield ProviderStreamChunk(
            delta="",
            done=True,
            usage={
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.total_tokens,
            },
        )

    async def health_check(self, model_identifier: str) -> Dict[str, Any]:
        if not self.api_key:
            return {"status": "unconfigured", "provider": self.provider_name, "detail": "API key not set"}
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self.base_url}/models", headers=self._headers())
            return {
                "status": "healthy" if r.status_code == 200 else "degraded",
                "provider": self.provider_name,
                "http_status": r.status_code,
            }
        except Exception as exc:
            return {"status": "unhealthy", "provider": self.provider_name, "detail": str(exc)}

    def get_capabilities(self, model_identifier: str) -> ProviderCapabilities:
        modalities = ["text"]
        if any(k in model_identifier.lower() for k in ("4o", "vision", "llava")):
            modalities.append("image")
        return ProviderCapabilities(
            modalities=modalities,
            supports_streaming=True,
            supports_tools=True,
            supports_json_mode=True,
            max_context_window=128000,
        )


class GeminiProvider(_HttpProviderMixin, BaseModelProvider):
    provider_name = "gemini"

    def __init__(self, api_key: str, base_url: str = "https://generativelanguage.googleapis.com/v1beta") -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    async def generate(self, req: ProviderRequest) -> ProviderResponse:
        if not self.api_key:
            raise ProviderError("gemini", "Missing GEMINI_API_KEY.", retryable=False)
        t0 = time.perf_counter()
        url = f"{self.base_url}/models/{req.model_identifier}:generateContent?key={self.api_key}"
        body: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": req.prompt}]}],
            "generationConfig": {"temperature": req.temperature, "maxOutputTokens": req.max_tokens},
        }
        if req.system_prompt:
            body["systemInstruction"] = {"parts": [{"text": req.system_prompt}]}
        try:
            async with httpx.AsyncClient(timeout=req.timeout_seconds) as client:
                resp = await client.post(url, json=body)
        except httpx.HTTPError as exc:
            raise ProviderError("gemini", f"Network error: {exc}", retryable=True)

        if resp.status_code >= 400:
            raise ProviderError("gemini", f"HTTP {resp.status_code}: {resp.text[:200]}", retryable=resp.status_code >= 500 or resp.status_code == 429)

        data = resp.json()
        candidates = data.get("candidates") or [{}]
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        output_text = "".join(p.get("text", "") for p in parts)
        usage = data.get("usageMetadata") or {}
        p_tok = int(usage.get("promptTokenCount") or _approx_tokens(req.prompt))
        c_tok = int(usage.get("candidatesTokenCount") or _approx_tokens(output_text))
        t_tok = int(usage.get("totalTokenCount") or (p_tok + c_tok))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        in_cost = float(req.metadata.get("input_cost_per_1k", 0.0))
        out_cost = float(req.metadata.get("output_cost_per_1k", 0.0))
        return ProviderResponse(
            output_text=output_text,
            model_identifier=req.model_identifier,
            provider="gemini",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            latency_ms=latency_ms,
            cost_usd=self.estimate_cost(p_tok, c_tok, in_cost, out_cost),
            cost_is_approximate=(in_cost == 0.0 and out_cost == 0.0),
        )

    async def stream(self, req: ProviderRequest) -> AsyncIterator[ProviderStreamChunk]:
        res = await self.generate(req)
        yield ProviderStreamChunk(delta=res.output_text, done=False)
        yield ProviderStreamChunk(
            delta="",
            done=True,
            usage={"prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens, "total_tokens": res.total_tokens},
        )

    async def health_check(self, model_identifier: str) -> Dict[str, Any]:
        if not self.api_key:
            return {"status": "unconfigured", "provider": "gemini", "detail": "API key not set"}
        return {"status": "healthy", "provider": "gemini"}

    def get_capabilities(self, model_identifier: str) -> ProviderCapabilities:
        return ProviderCapabilities(
            modalities=["text", "image", "audio", "document"],
            supports_streaming=True,
            supports_tools=True,
            supports_json_mode=True,
            max_context_window=1000000,
        )


class AnthropicProvider(_HttpProviderMixin, BaseModelProvider):
    provider_name = "anthropic"

    def __init__(self, api_key: str, base_url: str = "https://api.anthropic.com/v1") -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    async def generate(self, req: ProviderRequest) -> ProviderResponse:
        if not self.api_key:
            raise ProviderError("anthropic", "Missing ANTHROPIC_API_KEY.", retryable=False)
        t0 = time.perf_counter()
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body: Dict[str, Any] = {
            "model": req.model_identifier,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "messages": [{"role": "user", "content": req.prompt}],
        }
        if req.system_prompt:
            body["system"] = req.system_prompt
        try:
            async with httpx.AsyncClient(timeout=req.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/messages", headers=headers, json=body)
        except httpx.HTTPError as exc:
            raise ProviderError("anthropic", f"Network error: {exc}", retryable=True)
        if resp.status_code >= 400:
            raise ProviderError("anthropic", f"HTTP {resp.status_code}: {resp.text[:200]}", retryable=resp.status_code >= 500 or resp.status_code == 429)
        data = resp.json()
        blocks = data.get("content") or []
        output_text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage = data.get("usage") or {}
        p_tok = int(usage.get("input_tokens") or _approx_tokens(req.prompt))
        c_tok = int(usage.get("output_tokens") or _approx_tokens(output_text))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        in_cost = float(req.metadata.get("input_cost_per_1k", 0.0))
        out_cost = float(req.metadata.get("output_cost_per_1k", 0.0))
        return ProviderResponse(
            output_text=output_text,
            model_identifier=req.model_identifier,
            provider="anthropic",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            latency_ms=latency_ms,
            cost_usd=self.estimate_cost(p_tok, c_tok, in_cost, out_cost),
            cost_is_approximate=(in_cost == 0.0 and out_cost == 0.0),
        )

    async def stream(self, req: ProviderRequest) -> AsyncIterator[ProviderStreamChunk]:
        res = await self.generate(req)
        yield ProviderStreamChunk(delta=res.output_text, done=False)
        yield ProviderStreamChunk(delta="", done=True, usage={"prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens, "total_tokens": res.total_tokens})

    async def health_check(self, model_identifier: str) -> Dict[str, Any]:
        if not self.api_key:
            return {"status": "unconfigured", "provider": "anthropic", "detail": "API key not set"}
        return {"status": "healthy", "provider": "anthropic"}

    def get_capabilities(self, model_identifier: str) -> ProviderCapabilities:
        return ProviderCapabilities(
            modalities=["text", "image", "document"],
            supports_streaming=True,
            supports_tools=True,
            supports_json_mode=False,
            max_context_window=200000,
        )


class OllamaProvider(_HttpProviderMixin, BaseModelProvider):
    provider_name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        self.base_url = base_url.rstrip("/")

    async def generate(self, req: ProviderRequest) -> ProviderResponse:
        t0 = time.perf_counter()
        messages = []
        if req.system_prompt:
            messages.append({"role": "system", "content": req.system_prompt})
        messages.append({"role": "user", "content": req.prompt})
        try:
            async with httpx.AsyncClient(timeout=req.timeout_seconds) as client:
                resp = await client.post(
                    f"{self.base_url}/api/chat",
                    json={"model": req.model_identifier, "messages": messages, "stream": False},
                )
        except httpx.HTTPError as exc:
            raise ProviderError("ollama", f"Ollama unreachable: {exc}", retryable=True)
        if resp.status_code >= 400:
            raise ProviderError("ollama", f"HTTP {resp.status_code}: {resp.text[:200]}", retryable=False)
        data = resp.json()
        output_text = (data.get("message") or {}).get("content", "")
        p_tok = int(data.get("prompt_eval_count") or _approx_tokens(req.prompt))
        c_tok = int(data.get("eval_count") or _approx_tokens(output_text))
        return ProviderResponse(
            output_text=output_text,
            model_identifier=req.model_identifier,
            provider="ollama",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            cost_usd=0.0,
            cost_is_approximate=False,
        )

    async def stream(self, req: ProviderRequest) -> AsyncIterator[ProviderStreamChunk]:
        res = await self.generate(req)
        yield ProviderStreamChunk(delta=res.output_text, done=False)
        yield ProviderStreamChunk(delta="", done=True)

    async def health_check(self, model_identifier: str) -> Dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{self.base_url}/api/tags")
            return {"status": "healthy" if r.status_code == 200 else "unhealthy", "provider": "ollama"}
        except Exception as exc:
            return {"status": "unhealthy", "provider": "ollama", "detail": str(exc)}

    def get_capabilities(self, model_identifier: str) -> ProviderCapabilities:
        return ProviderCapabilities(modalities=["text"], supports_streaming=True, max_context_window=32768)


class HuggingFaceProvider(_HttpProviderMixin, BaseModelProvider):
    provider_name = "huggingface"

    def __init__(self, api_key: str, base_url: str = "https://api-inference.huggingface.co/models") -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    async def generate(self, req: ProviderRequest) -> ProviderResponse:
        if not self.api_key:
            raise ProviderError("huggingface", "Missing HUGGINGFACE_API_KEY.", retryable=False)
        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            async with httpx.AsyncClient(timeout=req.timeout_seconds) as client:
                resp = await client.post(
                    f"{self.base_url}/{req.model_identifier}",
                    headers=headers,
                    json={"inputs": req.prompt, "parameters": {"max_new_tokens": req.max_tokens, "temperature": max(0.01, req.temperature)}},
                )
        except httpx.HTTPError as exc:
            raise ProviderError("huggingface", f"Network error: {exc}", retryable=True)
        if resp.status_code >= 400:
            raise ProviderError("huggingface", f"HTTP {resp.status_code}: {resp.text[:200]}", retryable=resp.status_code >= 500)
        data = resp.json()
        output_text = data[0].get("generated_text", "") if isinstance(data, list) and data else str(data)
        p_tok = _approx_tokens(req.prompt)
        c_tok = _approx_tokens(output_text)
        return ProviderResponse(
            output_text=output_text,
            model_identifier=req.model_identifier,
            provider="huggingface",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            cost_usd=self.estimate_cost(p_tok, c_tok, float(req.metadata.get("input_cost_per_1k", 0.0)), float(req.metadata.get("output_cost_per_1k", 0.0))),
            cost_is_approximate=True,
        )

    async def stream(self, req: ProviderRequest) -> AsyncIterator[ProviderStreamChunk]:
        res = await self.generate(req)
        yield ProviderStreamChunk(delta=res.output_text, done=False)
        yield ProviderStreamChunk(delta="", done=True)

    async def health_check(self, model_identifier: str) -> Dict[str, Any]:
        if not self.api_key:
            return {"status": "unconfigured", "provider": "huggingface", "detail": "API key not set"}
        return {"status": "healthy", "provider": "huggingface"}

    def get_capabilities(self, model_identifier: str) -> ProviderCapabilities:
        return ProviderCapabilities(modalities=["text"], supports_streaming=False, max_context_window=8192)


class LocalDeterministicProvider(_HttpProviderMixin, BaseModelProvider):
    """
    Deterministic local inference engine for offline development, CI, and fallback testing.
    Explicitly identifies itself as `provider='local'` and never fabricates external API calls.
    """

    provider_name = "local"

    async def generate(self, req: ProviderRequest) -> ProviderResponse:
        t0 = time.perf_counter()
        # Simulate realistic tier-differentiated latency (tiny, non-blocking)
        tier_delay = {
            "neuroroute-small-local": 0.005,
            "neuroroute-medium-local": 0.012,
            "neuroroute-high-local": 0.020,
            "neuroroute-premium-local": 0.030,
        }.get(req.model_identifier, 0.008)
        await asyncio.sleep(tier_delay)

        prompt_l = req.prompt.lower().strip()
        rag_context = req.metadata.get("rag_context", "")
        tool_results = req.metadata.get("tool_results", "")

        if "simulate_error" in prompt_l:
            raise ProviderError("local", "Simulated provider failure triggered by prompt.", retryable=True)

        sections = []
        if rag_context:
            sections.append(f"Based on retrieved knowledge context:\n{rag_context[:600]}")
        if tool_results:
            sections.append(f"Tool execution results:\n{tool_results[:400]}")

        # Natural-language synthesis grounded in RAG / tool outputs
        if sections:
            output_text = "\n\n".join(sections)
        elif re.search(r"\b(def |class |function |sql|python|typescript|code)\b", prompt_l):
            output_text = (
                "To implement this cleanly:\n\n"
                "- Define clear input/output types and validate edge cases at boundaries.\n"
                "- Keep core logic modular and covered by deterministic unit tests."
            )
        elif re.search(r"\b(summarize|summary|tl;dr)\b", prompt_l):
            words = req.prompt.split()
            snippet = " ".join(words[:45])
            output_text = f"Summary: {snippet}{'...' if len(words) > 45 else ''}"
        elif re.search(r"\b(calculate|solve|equation|math|sum|compute)\b", prompt_l):
            output_text = f"Mathematical evaluation completed for: {req.prompt[:160]}"
        else:
            output_text = f"Response to your query ({req.prompt[:140]}): handled via {req.model_identifier}."

        p_tok = _approx_tokens(req.prompt + (req.system_prompt or ""))
        c_tok = _approx_tokens(output_text)
        in_cost = float(req.metadata.get("input_cost_per_1k", 0.0001))
        out_cost = float(req.metadata.get("output_cost_per_1k", 0.0002))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ProviderResponse(
            output_text=output_text,
            model_identifier=req.model_identifier,
            provider="local",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            latency_ms=latency_ms,
            cost_usd=self.estimate_cost(p_tok, c_tok, in_cost, out_cost),
            cost_is_approximate=True,
        )

    async def stream(self, req: ProviderRequest) -> AsyncIterator[ProviderStreamChunk]:
        res = await self.generate(req)
        tokens = res.output_text.split(" ")
        for idx, tok in enumerate(tokens):
            suffix = " " if idx < len(tokens) - 1 else ""
            yield ProviderStreamChunk(delta=tok + suffix, done=False)
            await asyncio.sleep(0.001)
        yield ProviderStreamChunk(
            delta="",
            done=True,
            usage={"prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens, "total_tokens": res.total_tokens},
        )

    async def health_check(self, model_identifier: str) -> Dict[str, Any]:
        return {"status": "healthy", "provider": "local", "model": model_identifier}

    def get_capabilities(self, model_identifier: str) -> ProviderCapabilities:
        return ProviderCapabilities(
            modalities=["text", "image", "document"],
            supports_streaming=True,
            supports_tools=True,
            supports_json_mode=True,
            max_context_window=128000,
        )


def build_provider_adapter(
    provider: str,
    api_key: str = "",
    base_url: str = "",
) -> BaseModelProvider:
    p = provider.lower().strip()
    if p == "local":
        return LocalDeterministicProvider()
    if p == "openai":
        return OpenAICompatibleProvider("openai", api_key, base_url or "https://api.openai.com/v1")
    if p == "groq":
        return OpenAICompatibleProvider("groq", api_key, base_url or "https://api.groq.com/openai/v1")
    if p == "openrouter":
        return OpenAICompatibleProvider(
            "openrouter",
            api_key,
            base_url or "https://openrouter.ai/api/v1",
            extra_headers={"HTTP-Referer": "https://neuroroute.dev", "X-Title": "NeuroRoute"},
        )
    if p == "gemini":
        return GeminiProvider(api_key, base_url or "https://generativelanguage.googleapis.com/v1beta")
    if p == "anthropic":
        return AnthropicProvider(api_key, base_url or "https://api.anthropic.com/v1")
    if p == "ollama":
        return OllamaProvider(base_url or "http://localhost:11434")
    if p == "huggingface":
        return HuggingFaceProvider(api_key, base_url or "https://api-inference.huggingface.co/models")
    raise ProviderError(p, f"Unsupported provider '{provider}'.", retryable=False)
