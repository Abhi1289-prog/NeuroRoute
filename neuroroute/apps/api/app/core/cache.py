"""Cache and sliding-window rate limiter abstraction (in-memory local, Redis-ready)."""
import threading
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, Optional, Tuple


class InMemoryCache:
    """Thread-safe TTL cache and sliding-window rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._store: Dict[str, Tuple[Any, Optional[float]]] = {}
        self._rate_windows: Dict[str, Deque[float]] = defaultdict(deque)

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            val, expires_at = item
            if expires_at is not None and time.monotonic() > expires_at:
                del self._store[key]
                return None
            return val

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        with self._lock:
            expires_at = (
                time.monotonic() + ttl_seconds if ttl_seconds is not None else None
            )
            self._store[key] = (value, expires_at)

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def check_rate_limit(
        self, bucket_key: str, limit: int, window_seconds: int = 60
    ) -> Tuple[bool, int, int]:
        """Return (allowed, remaining, reset_seconds)."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            dq = self._rate_windows[bucket_key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                reset_after = max(1, int(window_seconds - (now - dq[0])))
                return False, 0, reset_after
            dq.append(now)
            remaining = max(0, limit - len(dq))
            return True, remaining, window_seconds
