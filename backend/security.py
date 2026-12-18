"""Security utilities for WhyCalc backend: rate limiting, timeouts, and body limits."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")

MAX_REQUEST_BODY_BYTES = 6_500_000  # ~6.5 MB to cover base64 images safely
CALC_TIMEOUT_SECONDS = 2.5
AI_TIMEOUT_SECONDS = 32.0


class SlidingWindowRateLimiter:
    """Simple per-IP sliding-window rate limiter safe for single-worker async FastAPI."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def check(self, client_key: str) -> tuple[bool, int]:
        """Record a hit and return `(allowed, retry_after_seconds)`."""
        now = time.monotonic()
        cutoff = now - self.window_seconds

        async with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0


async def run_with_timeout(
    fn: Callable[..., T], *args, timeout_seconds: float = CALC_TIMEOUT_SECONDS, **kwargs
) -> T:
    """Run synchronous CPU-bound calculation in a worker thread with a hard timeout."""
    return await asyncio.wait_for(
        asyncio.to_thread(fn, *args, **kwargs),
        timeout=timeout_seconds,
    )
