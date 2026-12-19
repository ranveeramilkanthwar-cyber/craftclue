#!/usr/bin/env python3
"""
Craftclue — High-Concurrency SQLite WAL Persistence Layer
Designed for 1,000+ concurrent players with thread-local connections,
WAL journaling, busy timeouts, encrypted secret answer storage,
real scrypt user accounts, and privacy-preserving hashed-IP guest memory.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from security import decrypt_text, encrypt_text, hash_password, verify_password

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "craftclue.db"

_LOCAL = threading.local()
_INIT_LOCK = threading.Lock()
_SCHEMA_READY = False


def _ensure_schema(conn: sqlite3.Connection) -> None:
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return
    with _INIT_LOCK:
        if _SCHEMA_READY:
            return
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT UNIQUE,
            password_hash TEXT,
            ip_hash TEXT,
            is_guest INTEGER NOT NULL DEFAULT 1,
            played INTEGER NOT NULL DEFAULT 0,
            won INTEGER NOT NULL DEFAULT 0,
            streak INTEGER NOT NULL DEFAULT 0,
            max_streak INTEGER NOT NULL DEFAULT 0,
            dist_json TEXT NOT NULL DEFAULT '[0,0,0,0,0,0]',
            created_at INTEGER NOT NULL,
            last_seen INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_users_ip ON users(ip_hash, is_guest);

        CREATE TABLE IF NOT EXISTS domain_stats (
            user_id TEXT NOT NULL,
            domain TEXT NOT NULL,
            alpha REAL NOT NULL DEFAULT 1.0,
            beta REAL NOT NULL DEFAULT 1.0,
            attempts INTEGER NOT NULL DEFAULT 0,
            unlocked INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (user_id, domain),
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            word_enc TEXT NOT NULL,
            word_len INTEGER NOT NULL,
            domain TEXT NOT NULL,
            won INTEGER NOT NULL,
            attempts INTEGER NOT NULL,
            hints INTEGER NOT NULL DEFAULT 0,
            played_at INTEGER NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_history_user ON history(user_id, played_at DESC);

        CREATE TABLE IF NOT EXISTS rounds (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            payload_enc TEXT NOT NULL,
            guesses_json TEXT NOT NULL DEFAULT '[]',
            hints_used INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'playing',
            created_at INTEGER NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_rounds_user ON rounds(user_id, created_at DESC);
    """)
        conn.commit()
        _SCHEMA_READY = True


def get_conn() -> sqlite3.Connection:
    conn = getattr(_LOCAL, "conn", None)
    if conn is None:
        conn = sqlite3.connect(str(DB_PATH), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA foreign_keys=ON;")
        _ensure_schema(conn)
        _LOCAL.conn = conn
    return conn


def init_db() -> None:
    _ensure_schema(get_conn())


def _now() -> int:
    return int(time.time())


def get_or_create_visitor(session_user_id: Optional[str], ip_hash_val: str) -> Tuple[dict, bool]:
    """Resolve user by signed session cookie first, then returning hashed-IP guest, else create guest."""
    conn = get_conn()
    now = _now()
    if session_user_id:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (session_user_id,)).fetchone()
        if row:
            conn.execute("UPDATE users SET last_seen = ? WHERE id = ?", (now, row["id"]))
            conn.commit()
            return dict(row), False

    # Returning guest recognized safely via HMAC-hashed IP
    row = conn.execute(
        "SELECT * FROM users WHERE ip_hash = ? AND is_guest = 1 ORDER BY last_seen DESC LIMIT 1",
        (ip_hash_val,),
    ).fetchone()
    if row:
        conn.execute("UPDATE users SET last_seen = ? WHERE id = ?", (now, row["id"]))
        conn.commit()
        return dict(row), True

    uid = "u_" + secrets.token_hex(12)
    conn.execute(
        "INSERT INTO users (id, username, password_hash, ip_hash, is_guest, created_at, last_seen) VALUES (?, NULL, NULL, ?, 1, ?, ?)",
        (uid, ip_hash_val, now, now),
    )
    conn.commit()
    return dict(conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()), True


def register_user(username: str, password: str, guest_id: Optional[str], ip_hash_val: str) -> Tuple[Optional[dict], Optional[str]]:
    clean = username.strip()
    if len(clean) < 3 or len(clean) > 24 or not clean.replace("_", "").isalnum():
        return None, "Username must be 3–24 letters, numbers, or underscores."
    if len(password) < 6 or len(password) > 128:
        return None, "Password must be at least 6 characters."

    conn = get_conn()
    exists = conn.execute("SELECT id FROM users WHERE lower(username) = lower(?)", (clean,)).fetchone()
    if exists:
        return None, "That username is already taken."

    pw_hash = hash_password(password)
    now = _now()

    # Upgrade the visitor's existing guest record so they keep all history & streaks!
    if guest_id:
        guest = conn.execute("SELECT * FROM users WHERE id = ? AND is_guest = 1", (guest_id,)).fetchone()
        if guest:
            conn.execute(
                "UPDATE users SET username = ?, password_hash = ?, is_guest = 0, ip_hash = ?, last_seen = ? WHERE id = ?",
                (clean, pw_hash, ip_hash_val, now, guest_id),
            )
            conn.commit()
            return dict(conn.execute("SELECT * FROM users WHERE id = ?", (guest_id,)).fetchone()), None

    uid = "u_" + secrets.token_hex(12)
    conn.execute(
        "INSERT INTO users (id, username, password_hash, ip_hash, is_guest, created_at, last_seen) VALUES (?, ?, ?, ?, 0, ?, ?)",
        (uid, clean, pw_hash, ip_hash_val, now, now),
    )
    conn.commit()
    return dict(conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()), None


def login_user(username: str, password: str) -> Tuple[Optional[dict], Optional[str]]:
    conn = get_conn()
    row = conn.execute("SELECT * FROM users WHERE lower(username) = lower(?) AND is_guest = 0", (username.strip(),)).fetchone()
    if not row or not row["password_hash"] or not verify_password(password, row["password_hash"]):
        return None, "Invalid username or password."
    conn.execute("UPDATE users SET last_seen = ? WHERE id = ?", (_now(), row["id"]))
    conn.commit()
    return dict(row), None


def save_round(user_id: str, entry: dict) -> str:
    rid = "r_" + secrets.token_hex(10)
    enc = encrypt_text(json.dumps({
        "word": entry["word"],
        "domain": entry["domain"],
        "difficulty": entry["difficulty"],
        "q": entry["q"],
        "def": entry.get("def", ""),
        "hint": entry.get("hint", ""),
        "code": entry.get("code", ""),
    }))
    conn = get_conn()
    conn.execute(
        "INSERT INTO rounds (id, user_id, payload_enc, guesses_json, hints_used, status, created_at) VALUES (?, ?, ?, '[]', 0, 'playing', ?)",
        (rid, user_id, enc, _now()),
    )
    conn.commit()
    return rid


def load_round(round_id: str, user_id: str) -> Optional[Tuple[dict, dict]]:
    conn = get_conn()
    row = conn.execute("SELECT * FROM rounds WHERE id = ? AND user_id = ?", (round_id, user_id)).fetchone()
    if not row:
        return None
    dec = decrypt_text(row["payload_enc"])
    if not dec:
        return None
    return dict(row), json.loads(dec)


def update_round(round_id: str, guesses: List[str], hints_used: int, status: str) -> None:
    conn = get_conn()
    conn.execute(
        "UPDATE rounds SET guesses_json = ?, hints_used = ?, status = ? WHERE id = ?",
        (json.dumps(guesses), hints_used, status, round_id),
    )
    conn.commit()


def record_game_outcome(user_id: str, word: str, domain: str, won: bool, attempts: int, hints: int) -> None:
    conn = get_conn()
    u = conn.execute("SELECT played, won, streak, max_streak, dist_json FROM users WHERE id = ?", (user_id,)).fetchone()
    if not u:
        return
    played = int(u["played"]) + 1
    won_total = int(u["won"]) + (1 if won else 0)
    streak = (int(u["streak"]) + 1) if won else 0
    max_streak = max(int(u["max_streak"]), streak)
    dist = json.loads(u["dist_json"])
    if won and 1 <= attempts <= 6:
        dist[attempts - 1] += 1

    conn.execute(
        "UPDATE users SET played=?, won=?, streak=?, max_streak=?, dist_json=?, last_seen=? WHERE id=?",
        (played, won_total, streak, max_streak, json.dumps(dist), _now(), user_id),
    )

    ds = conn.execute("SELECT alpha, beta, attempts, unlocked FROM domain_stats WHERE user_id=? AND domain=?", (user_id, domain)).fetchone()
    weight = max(0.35, 1.0 - 0.15 * hints - 0.06 * max(0, attempts - 3))
    if ds:
        na = float(ds["alpha"]) + (weight if won else 0.0)
        nb = float(ds["beta"]) + (0.0 if won else 1.0)
        conn.execute(
            "UPDATE domain_stats SET alpha=?, beta=?, attempts=?, unlocked=? WHERE user_id=? AND domain=?",
            (na, nb, int(ds["attempts"]) + 1, int(ds["unlocked"]) + (1 if won else 0), user_id, domain),
        )
    else:
        conn.execute(
            "INSERT INTO domain_stats (user_id, domain, alpha, beta, attempts, unlocked) VALUES (?, ?, ?, ?, 1, ?)",
            (user_id, domain, 1.0 + (weight if won else 0.0), 1.0 + (0.0 if won else 1.0), 1 if won else 0),
        )

    conn.execute(
        "INSERT INTO history (user_id, word_enc, word_len, domain, won, attempts, hints, played_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (user_id, encrypt_text(word), len(word), domain, 1 if won else 0, attempts, hints, _now()),
    )
    conn.commit()


def get_domain_mastery_map(user_id: str) -> Dict[str, dict]:
    conn = get_conn()
    rows = conn.execute("SELECT domain, alpha, beta, attempts, unlocked FROM domain_stats WHERE user_id = ?", (user_id,)).fetchall()
    out: Dict[str, dict] = {}
    for r in rows:
        a, b = float(r["alpha"]), float(r["beta"])
        out[r["domain"]] = {
            "mastery": a / (a + b),
            "masteryPct": round((a / (a + b)) * 100),
            "attempts": int(r["attempts"]),
            "unlocked": int(r["unlocked"]),
        }
    return out


def get_user_summary(user_id: str) -> dict:
    conn = get_conn()
    u = conn.execute("SELECT id, username, is_guest, played, won, streak, max_streak, dist_json FROM users WHERE id = ?", (user_id,)).fetchone()
    if not u:
        return {}
    h_rows = conn.execute(
        "SELECT word_enc, word_len, domain, won, attempts, hints, played_at FROM history WHERE user_id = ? ORDER BY played_at DESC LIMIT 30",
        (user_id,),
    ).fetchall()
    history = []
    for hr in h_rows:
        dec = decrypt_text(hr["word_enc"]) or "????"
        history.append({
            "word": dec,
            "len": int(hr["word_len"]),
            "domain": hr["domain"],
            "won": bool(hr["won"]),
            "attempts": int(hr["attempts"]),
            "hints": int(hr["hints"]),
            "playedAt": int(hr["played_at"]),
        })
    return {
        "user": {
            "username": u["username"] or "Guest Visitor",
            "isGuest": bool(u["is_guest"]),
        },
        "stats": {
            "played": int(u["played"]),
            "won": int(u["won"]),
            "streak": int(u["streak"]),
            "maxStreak": int(u["max_streak"]),
            "dist": json.loads(u["dist_json"]),
            "domains": get_domain_mastery_map(user_id),
        },
        "history": history,
    }


def reset_user_progress(user_id: str) -> None:
    conn = get_conn()
    conn.execute("UPDATE users SET played=0, won=0, streak=0, max_streak=0, dist_json='[0,0,0,0,0,0]' WHERE id=?", (user_id,))
    conn.execute("DELETE FROM domain_stats WHERE user_id=?", (user_id,))
    conn.execute("DELETE FROM history WHERE user_id=?", (user_id,))
    conn.execute("DELETE FROM rounds WHERE user_id=?", (user_id,))
    conn.commit()
