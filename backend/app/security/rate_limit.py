"""Small in-process sliding-window limiter for API abuse protection.

For a horizontally scaled deployment, replace this store with Redis.  The API
contract (429 plus Retry-After) stays the same.

Every request is counted against the client IP, and, when it carries a bearer
token, also against that token. Sending a fresh random token per request
therefore does not escape the limit: the IP bucket still fills up.

The client IP comes from X-Forwarded-For only as far as trusted proxies go.
Each trusted proxy appends the address it saw, so the entry
`trusted_proxy_hops` from the right is the one a client cannot forge; anything
to its left is client-supplied and ignored.
"""
from __future__ import annotations

import hashlib
import time
from collections import deque

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import settings


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app,
        requests: int,
        window_seconds: int,
        ip_requests: int | None = None,
        trusted_proxy_hops: int = 0,
        max_keys: int = 50_000,
    ):
        super().__init__(app)
        self.requests = requests
        self.window_seconds = window_seconds
        self.ip_requests = ip_requests or requests
        self.trusted_proxy_hops = max(0, trusted_proxy_hops)
        self.max_keys = max_keys
        self.windows: dict[str, deque[float]] = {}
        self._last_prune = time.monotonic()

    def _client_ip(self, request: Request) -> str:
        peer = request.client.host if request.client else "unknown"
        if self.trusted_proxy_hops == 0:
            return peer
        hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
        if len(hops) >= self.trusted_proxy_hops:
            return hops[-self.trusted_proxy_hops]
        return peer

    @staticmethod
    def _token_key(request: Request) -> str | None:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer ") and auth[7:].strip():
            # Never retain a raw access token as the limiter key.
            return "token:" + hashlib.sha256(auth[7:].strip().encode()).hexdigest()
        return None

    def _prune(self, now: float) -> None:
        """Drop windows with no hits inside the current window."""
        cutoff = now - self.window_seconds
        for key in [k for k, w in self.windows.items() if not w or w[-1] <= cutoff]:
            del self.windows[key]
        self._last_prune = now

    def _blocked(self, key: str, limit: int, now: float) -> int | None:
        """Retry-After seconds if `key` is over `limit`, else None (no side effects)."""
        window = self.windows.get(key)
        if not window:
            return None
        cutoff = now - self.window_seconds
        while window and window[0] <= cutoff:
            window.popleft()
        if len(window) >= limit:
            return max(1, int(self.window_seconds - (now - window[0])) + 1)
        return None

    async def dispatch(self, request: Request, call_next):
        if not request.url.path.startswith("/api/"):
            return await call_next(request)
        now = time.monotonic()
        if now - self._last_prune >= self.window_seconds or len(self.windows) >= self.max_keys:
            self._prune(now)

        checks = [("ip:" + self._client_ip(request), self.ip_requests)]
        token_key = self._token_key(request)
        if token_key:
            checks.append((token_key, self.requests))

        for key, limit in checks:
            retry_after = self._blocked(key, limit, now)
            if retry_after is not None:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Please retry shortly."},
                    headers={"Retry-After": str(retry_after)},
                )
        for key, _ in checks:
            if key not in self.windows:
                while len(self.windows) >= self.max_keys:
                    # Still full after pruning: evict the oldest-created key so
                    # memory stays bounded without locking everyone out.
                    self.windows.pop(next(iter(self.windows)))
                self.windows[key] = deque()
            self.windows[key].append(now)
        return await call_next(request)


def add_rate_limit_middleware(app) -> None:
    app.add_middleware(
        RateLimitMiddleware,
        requests=settings.api_rate_limit_requests,
        window_seconds=settings.api_rate_limit_window_seconds,
        ip_requests=settings.api_rate_limit_ip_requests,
        trusted_proxy_hops=settings.trusted_proxy_hops,
    )
