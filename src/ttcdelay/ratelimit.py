"""Per-client sliding-window rate limit for the API (no dependency beyond the standard library).

The free host gives the API a tenth of a CPU, so one busy client could starve everyone else.
``SlidingWindowLimiter`` allows each key ``limit_per_min`` requests in any 60-second window.
Memory stays bounded: a key idle for over 60 s has nothing left in its window and is dropped.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable

WINDOW_SECONDS = 60.0


class SlidingWindowLimiter:
    """``check(key)`` is ``None`` when allowed (and counted), else the seconds to wait.

    ``limit_per_min <= 0`` disables the limit. Only allowed requests are counted, so a client
    retrying while refused does not push its own wait further out. Keys are kept in the order
    of their latest allowed request, so dropping idle keys only looks at the oldest ones.
    Thread-safe: FastAPI runs sync dependencies in a thread pool.
    """

    def __init__(self, limit_per_min: int, now: Callable[[], float] = time.monotonic):
        self.limit = int(limit_per_min)
        self._now = now
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def _evict(self, t: float) -> None:
        cutoff = t - WINDOW_SECONDS
        while self._hits:
            key, stamps = next(iter(self._hits.items()))
            if stamps[-1] > cutoff:
                break
            del self._hits[key]

    def check(self, key: str) -> int | None:
        if self.limit <= 0:
            return None
        with self._lock:
            t = self._now()
            self._evict(t)
            stamps = self._hits.get(key)
            if stamps is None:
                stamps = self._hits[key] = deque()
            cutoff = t - WINDOW_SECONDS
            while stamps and stamps[0] <= cutoff:
                stamps.popleft()
            if len(stamps) >= self.limit:
                return max(1, math.ceil(stamps[0] + WINDOW_SECONDS - t))
            stamps.append(t)
            self._hits.move_to_end(key)
            return None

    def keys(self) -> list[str]:
        """Keys with a request in the last 60 s, least recently allowed first."""
        with self._lock:
            self._evict(self._now())
            return list(self._hits)

    def __len__(self) -> int:
        return len(self.keys())
