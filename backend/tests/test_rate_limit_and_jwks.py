"""Rate limiter bypass/growth and JWKS refetch amplification."""
import json
import secrets
import time

import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwk, jwt

from app.dependencies import auth
from app.security.rate_limit import RateLimitMiddleware


def _app(**kwargs) -> tuple[TestClient, RateLimitMiddleware]:
    app = FastAPI()

    @app.get("/api/ping")
    def ping():
        return {"ok": True}

    app.add_middleware(RateLimitMiddleware, **kwargs)
    client = TestClient(app)
    client.get("/api/ping")  # build the middleware stack
    mw = app.middleware_stack
    while not isinstance(mw, RateLimitMiddleware):
        mw = mw.app
    mw.windows.clear()
    return client, mw


def test_random_token_per_request_is_still_limited():
    client, _ = _app(requests=3, window_seconds=60, ip_requests=5)
    codes = [
        client.get("/api/ping", headers={"Authorization": f"Bearer {secrets.token_hex(8)}"}).status_code
        for _ in range(8)
    ]
    assert codes[:5] == [200] * 5
    assert codes[5:] == [429] * 3


def test_same_token_hits_per_token_limit():
    client, _ = _app(requests=2, window_seconds=60, ip_requests=100)
    h = {"Authorization": "Bearer abc"}
    assert [client.get("/api/ping", headers=h).status_code for _ in range(3)] == [200, 200, 429]


def test_spoofed_forwarded_for_does_not_reset_limit():
    client, _ = _app(requests=100, window_seconds=60, ip_requests=2, trusted_proxy_hops=1)
    codes = []
    for i in range(4):
        # Client-controlled prefix changes, proxy-appended last hop does not.
        xff = f"10.0.0.{i}, 203.0.113.7"
        codes.append(client.get("/api/ping", headers={"X-Forwarded-For": xff}).status_code)
    assert codes == [200, 200, 429, 429]


def test_forwarded_for_ignored_without_trusted_proxy():
    client, _ = _app(requests=100, window_seconds=60, ip_requests=2, trusted_proxy_hops=0)
    codes = [
        client.get("/api/ping", headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code for i in range(3)
    ]
    assert codes == [200, 200, 429]


def test_expired_windows_are_pruned(monkeypatch):
    client, mw = _app(requests=100, window_seconds=10, ip_requests=1000)
    clock = [1000.0]
    monkeypatch.setattr("app.security.rate_limit.time.monotonic", lambda: clock[0])
    mw._last_prune = clock[0]
    for i in range(50):
        client.get("/api/ping", headers={"Authorization": f"Bearer t{i}"})
    assert len(mw.windows) == 51  # 50 tokens + 1 ip
    clock[0] += 11
    client.get("/api/ping")
    assert len(mw.windows) == 1


def test_key_store_is_bounded():
    client, mw = _app(requests=100, window_seconds=60, ip_requests=10_000, max_keys=20)
    for i in range(100):
        client.get("/api/ping", headers={"Authorization": f"Bearer t{i}"})
    assert len(mw.windows) <= 20


# ── JWKS ───────────────────────────────────────────────────────────────────


def _keypair(kid):
    priv = ec.generate_private_key(ec.SECP256R1())
    from cryptography.hazmat.primitives import serialization

    pem = priv.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    pub = jwk.construct(
        priv.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        ),
        "ES256",
    ).to_dict()
    pub = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in pub.items()}
    pub["kid"] = kid
    return pem, pub


def _token(pem, kid, sub="user-1"):
    return jwt.encode(
        {"sub": sub, "aud": "authenticated", "exp": int(time.time()) + 600},
        pem,
        algorithm="ES256",
        headers={"kid": kid},
    )


class _Creds:
    def __init__(self, token):
        self.credentials = token


@pytest.fixture
def jwks_server(monkeypatch):
    state = {"keys": [], "fetches": 0}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return json.loads(json.dumps({"keys": state["keys"]}))

    def fake_get(url, timeout):
        state["fetches"] += 1
        return Resp()

    monkeypatch.setattr(auth.httpx, "get", fake_get)
    monkeypatch.setattr(auth, "_jwks_cache", None)
    monkeypatch.setattr(auth, "_last_forced_refresh", float("-inf"))
    return state


def test_valid_token_verifies(jwks_server):
    pem, pub = _keypair("k1")
    jwks_server["keys"] = [pub]
    assert auth.verify_token(_Creds(_token(pem, "k1"))) == "user-1"


def test_junk_tokens_do_not_refetch_jwks(jwks_server):
    pem, pub = _keypair("k1")
    other_pem, _ = _keypair("k1")
    jwks_server["keys"] = [pub]
    auth.verify_token(_Creds(_token(pem, "k1")))
    base = jwks_server["fetches"]

    for _ in range(20):
        assert auth.verify_token(_Creds(secrets.token_urlsafe(30))) is None
        # Signed by a stranger but claiming a known kid: invalid, not a rotation.
        assert auth.verify_token(_Creds(_token(other_pem, "k1"))) is None
    assert jwks_server["fetches"] == base


def test_key_rotation_refetches_once_then_throttles(jwks_server):
    pem1, pub1 = _keypair("k1")
    pem2, pub2 = _keypair("k2")
    jwks_server["keys"] = [pub1]
    assert auth.verify_token(_Creds(_token(pem1, "k1"))) == "user-1"

    jwks_server["keys"] = [pub1, pub2]  # rotation
    assert auth.verify_token(_Creds(_token(pem2, "k2"))) == "user-1"
    fetches = jwks_server["fetches"]

    # Unknown kids after that cannot trigger more fetches within the interval.
    for i in range(10):
        pem_x, _ = _keypair(f"x{i}")
        assert auth.verify_token(_Creds(_token(pem_x, f"x{i}"))) is None
    assert jwks_server["fetches"] == fetches
