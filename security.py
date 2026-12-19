#!/usr/bin/env python3
"""
Craftclue — Security Primitives (Pure Python 3 stdlib, zero external deps)
- scrypt password hashing with random per-user salt + constant-time verify
- HMAC-SHA256 signed session tokens (cookie-based, expiring)
- Privacy-preserving IP hashing (HMAC-SHA256; never stores raw IP)
- Authenticated Encrypt-then-MAC envelope (CTR keystream via HMAC + MAC tag)
- Thread-safe sliding-window per-IP rate limiter (anti-scraper / brute force)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Optional

BASE_DIR = Path(__file__).resolve().parent
SECRET_FILE = BASE_DIR / ".craftclue_secret"


def load_or_create_secret() -> bytes:
    env_key = os.environ.get("CRAFTCLUE_SECRET", "").strip()
    if len(env_key) >= 32:
        return hashlib.sha256(env_key.encode("utf-8")).digest()
    if SECRET_FILE.exists():
        raw = SECRET_FILE.read_bytes().strip()
        if len(raw) >= 32:
            return raw[:32]
    key = secrets.token_bytes(32)
    try:
        SECRET_FILE.write_bytes(key)
    except OSError:
        pass
    return key


MASTER_SECRET = load_or_create_secret()
ENC_KEY = hmac.new(MASTER_SECRET, b"craftclue:enc:v1", hashlib.sha256).digest()
MAC_KEY = hmac.new(MASTER_SECRET, b"craftclue:mac:v1", hashlib.sha256).digest()
IP_KEY = hmac.new(MASTER_SECRET, b"craftclue:ip:v1", hashlib.sha256).digest()
SESS_KEY = hmac.new(MASTER_SECRET, b"craftclue:sess:v1", hashlib.sha256).digest()


def _b64u_enc(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_dec(token: str) -> bytes:
    pad = "=" * (-len(token) % 4)
    return base64.urlsafe_b64decode(token + pad)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt${_b64u_enc(salt)}${_b64u_enc(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_b64, dk_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt = _b64u_dec(salt_b64)
        expected = _b64u_dec(dk_b64)
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def hash_ip(ip_addr: str) -> str:
    return hmac.new(IP_KEY, ip_addr.strip().encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def _keystream(nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hmac.new(ENC_KEY, nonce + counter.to_bytes(8, "big"), hashlib.sha256).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def encrypt_text(plaintext: str) -> str:
    """Encrypt-then-MAC authenticated envelope (random nonce + HMAC-CTR + SHA256 tag)."""
    pt = plaintext.encode("utf-8")
    nonce = secrets.token_bytes(16)
    ks = _keystream(nonce, len(pt))
    ct = bytes(a ^ b for a, b in zip(pt, ks))
    tag = hmac.new(MAC_KEY, nonce + ct, hashlib.sha256).digest()
    return _b64u_enc(nonce + tag + ct)


def decrypt_text(envelope: str) -> Optional[str]:
    """Verify MAC in constant time before decrypting."""
    try:
        raw = _b64u_dec(envelope)
        if len(raw) < 48:
            return None
        nonce, tag, ct = raw[:16], raw[16:48], raw[48:]
        expected = hmac.new(MAC_KEY, nonce + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected):
            return None
        ks = _keystream(nonce, len(ct))
        pt = bytes(a ^ b for a, b in zip(ct, ks))
        return pt.decode("utf-8")
    except Exception:
        return None


def sign_session(user_id: str, ttl_seconds: int = 60 * 60 * 24 * 30) -> str:
    exp = int(time.time()) + ttl_seconds
    payload = f"{user_id}.{exp}".encode("ascii")
    sig = hmac.new(SESS_KEY, payload, hashlib.sha256).digest()
    return f"{_b64u_enc(payload)}.{_b64u_enc(sig)}"


def verify_session(token: str) -> Optional[str]:
    try:
        parts = token.split(".")
        if len(parts) != 2:
            return None
        payload = _b64u_dec(parts[0])
        sig = _b64u_dec(parts[1])
        expected = hmac.new(SESS_KEY, payload, hashlib.sha256).digest()
        if not hmac.compare_digest(sig, expected):
            return None
        text = payload.decode("ascii")
        user_id, exp_s = text.rsplit(".", 1)
        if int(exp_s) < int(time.time()):
            return None
        return user_id
    except Exception:
        return None


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter to stop scrapers & floods."""

    def __init__(self, max_requests: int, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()
        self._last_gc = time.monotonic()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            # Periodic cleanup to bound memory under many IPs
            if now - self._last_gc > 60:
                stale = [k for k, q in self._hits.items() if not q or q[-1] < cutoff]
                for k in stale:
                    del self._hits[k]
                self._last_gc = now

            q = self._hits.setdefault(key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True
