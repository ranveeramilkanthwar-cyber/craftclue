#!/usr/bin/env python3
"""
Craftclue — Encrypted Playable Clue Vault (`data/clues_vault.ccv`)
Stores the compressed & authenticated encrypted clue pack for GitHub / server startup
so raw answers and trivia questions are NOT stored in readable plaintext in the repo.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import zlib
from pathlib import Path
from typing import List

BASE_DIR = Path(__file__).resolve().parent
VAULT_PATH = BASE_DIR / "data" / "clues_vault.ccv"

# Runtime envelope derivation key (override with CRAFTCLUE_VAULT_KEY in production)
_BASE_PEPPER = (
    os.environ.get("CRAFTCLUE_VAULT_KEY")
    or "craftclue::v1::multi-field-wordle::20-domains::4-8-letters"
).encode("utf-8")


def _derive_keys(salt: bytes) -> tuple[bytes, bytes]:
    enc_k = hmac.new(_BASE_PEPPER, b"enc|" + salt, hashlib.sha256).digest()
    mac_k = hmac.new(_BASE_PEPPER, b"mac|" + salt, hashlib.sha256).digest()
    return enc_k, mac_k


def _stream(enc_k: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < length:
        out.extend(hmac.new(enc_k, nonce + ctr.to_bytes(8, "big"), hashlib.sha256).digest())
        ctr += 1
    return bytes(out[:length])


def seal_vault(records: List[dict], out_path: Path = VAULT_PATH) -> int:
    """Compress + Encrypt-then-MAC records into an opaque `.ccv` vault file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(records, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    comp = zlib.compress(raw, level=9)

    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    enc_k, mac_k = _derive_keys(salt)
    ks = _stream(enc_k, nonce, len(comp))
    ct = bytes(a ^ b for a, b in zip(comp, ks))
    tag = hmac.new(mac_k, salt + nonce + ct, hashlib.sha256).digest()

    envelope = b"CCV1" + salt + nonce + tag + ct
    out_path.write_bytes(envelope)
    return len(envelope)


def open_vault(in_path: Path = VAULT_PATH) -> List[dict]:
    """Verify MAC + decrypt + decompress `.ccv` vault file."""
    if not in_path.exists():
        return []
    blob = in_path.read_bytes()
    if len(blob) < 68 or blob[:4] != b"CCV1":
        raise ValueError("Invalid vault header")

    salt, nonce, tag, ct = blob[4:20], blob[20:36], blob[36:68], blob[68:]
    enc_k, mac_k = _derive_keys(salt)
    expected = hmac.new(mac_k, salt + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("Vault integrity check failed")

    ks = _stream(enc_k, nonce, len(ct))
    comp = bytes(a ^ b for a, b in zip(ct, ks))
    dec = zlib.decompressobj()
    raw = dec.decompress(comp) + dec.flush()
    return json.loads(raw.decode("utf-8"))
