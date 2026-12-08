"""Common provider interface, normalized request/response contracts, and circuit breaker."""
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional


@dataclass
class ProviderCapabilities:
    modalities: List[str] = field(default_factory=lambda: ["text"])
    supports_streaming: bool = True
    supports_tools: bool = False
    supports_json_mode: bool = False
    max_context_window: int = 8192


@dataclass
class ProviderRequest:
    prompt: str
    model_identifier: str
    system_prompt: str = ""
    max_tokens: int = 1024
    temperature: float = 0.2
    timeout_seconds: float = 30.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProviderResponse:
    output_text: str
    model_identifier: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    cost_usd: float
    cost_is_approximate: bool = False
    raw_finish_reason: str = "stop"


@dataclass
class ProviderStreamChunk:
    delta: str
    done: bool = False
    usage: Optional[Dict[str, int]] = None


class ProviderError(Exception):
    def __init__(self, provider: str, message: str, retryable: bool = True) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.message = message
        self.retryable = retryable


class CircuitBreaker:
    """Per-provider/model circuit breaker to isolate failing upstreams."""

    def __init__(self, failure_threshold: int = 3, recovery_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._failures: Dict[str, int] = {}
        self._opened_at: Dict[str, float] = {}

    def allow_request(self, key: str) -> bool:
        opened = self._opened_at.get(key)
        if opened is None:
            return True
        if time.monotonic() - opened >= self.recovery_seconds:
            # Half-open: allow one probe
            return True
        return False

    def record_success(self, key: str) -> None:
        self._failures.pop(key, None)
        self._opened_at.pop(key, None)

    def record_failure(self, key: str) -> None:
        count = self._failures.get(key, 0) + 1
        self._failures[key] = count
        if count >= self.failure_threshold:
            self._opened_at[key] = time.monotonic()

    def status(self, key: str) -> str:
        if key not in self._opened_at:
            return "closed"
        if time.monotonic() - self._opened_at[key] >= self.recovery_seconds:
            return "half_open"
        return "open"


class BaseModelProvider(ABC):
    provider_name: str = "base"

    @abstractmethod
    async def generate(self, req: ProviderRequest) -> ProviderResponse:
        ...

    @abstractmethod
    async def stream(self, req: ProviderRequest) -> AsyncIterator[ProviderStreamChunk]:
        ...

    @abstractmethod
    async def health_check(self, model_identifier: str) -> Dict[str, Any]:
        ...

    @abstractmethod
    def estimate_cost(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        input_cost_per_1k: float,
        output_cost_per_1k: float,
    ) -> float:
        ...

    @abstractmethod
    def get_capabilities(self, model_identifier: str) -> ProviderCapabilities:
        ...
