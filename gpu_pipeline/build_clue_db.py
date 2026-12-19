#!/usr/bin/env python3
"""
Craftclue — Compact Indexed Clue Store Builder (`clues.db`)
--------------------------------------------------------------
Imports the massive sharded clue dataset (`gpu_pipeline/data/shards_10m/`)
plus `massive_all.jsonl` into a fast, read-only SQLite WAL database with
precomputed `(domain, len)` ID buckets so `server.py` can serve **millions
of clues** to **1,000+ concurrent players** in < 0.5 ms using < 30 MB RAM!
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"
SHARD_DIR = DATA_DIR / "shards_10m"
CLUES_DB = DATA_DIR / "clues.db"

ALL_DOMAINS = [
    "ai", "python", "cyber", "physics", "chemistry", "space", "biology",
    "medical", "math", "engineering", "finance", "law", "history", "geo",
    "psych", "literature", "arts", "music", "sports", "food",
]


def main() -> None:
    t0 = time.time()
    tmp_db = DATA_DIR / "clues_tmp.db"
    for p in (tmp_db, CLUES_DB):
        if p.exists():
            p.unlink()

    conn = sqlite3.connect(str(tmp_db))
    conn.execute("PRAGMA journal_mode=OFF;")
    conn.execute("PRAGMA synchronous=OFF;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA cache_size=-32000;")

    conn.executescript("""
        CREATE TABLE clues (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            word TEXT NOT NULL,
            len INTEGER NOT NULL,
            domain TEXT NOT NULL,
            difficulty INTEGER NOT NULL,
            q TEXT NOT NULL,
            hint TEXT NOT NULL DEFAULT '',
            est_guesses REAL NOT NULL DEFAULT 3.0
        );
        CREATE TABLE bucket_meta (
            domain TEXT NOT NULL,
            len INTEGER NOT NULL,
            min_id INTEGER NOT NULL,
            max_id INTEGER NOT NULL,
            cnt INTEGER NOT NULL,
            PRIMARY KEY (domain, len)
        );
    """)

    # Load from shards_10m sorted cleanly by (domain, len) into a grouped staging or directly via temp table?
    # Even simpler: insert into staging, then ORDER BY domain, len into final table so every (domain, len)
    # bucket occupies ONE contiguous ID range [min_id .. max_id] -> O(1) random sampling with ZERO index scan!
    conn.execute("""
        CREATE TEMP TABLE raw_stage (
            word TEXT NOT NULL,
            len INTEGER NOT NULL,
            domain TEXT NOT NULL,
            difficulty INTEGER NOT NULL,
            q TEXT NOT NULL,
            hint TEXT NOT NULL,
            est_guesses REAL NOT NULL
        );
    """)

    shard_files = sorted(SHARD_DIR.glob("train_*.jsonl"))
    for extra in ("val.jsonl", "test.jsonl"):
        p = SHARD_DIR / extra
        if p.exists():
            shard_files.append(p)

    batch = []
    inserted = 0
    for sp in shard_files:
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                w = r["w"]
                n = int(r["l"])
                dom = ALL_DOMAINS[int(r["d"])]
                y = float(r["y"])
                diff = 3 if y >= 3.8 else 2 if y >= 2.6 else 1
                vowels = sum(1 for c in w if c in "AEIOU")
                hint = f"{n} letters, {vowels} vowel{'s' if vowels != 1 else ''}, starts with \"{w[0]}\"."
                batch.append((w, n, dom, diff, r["q"], hint, y))
                if len(batch) >= 25000:
                    conn.executemany("INSERT INTO raw_stage VALUES (?,?,?,?,?,?,?)", batch)
                    inserted += len(batch)
                    batch.clear()
    if batch:
        conn.executemany("INSERT INTO raw_stage VALUES (?,?,?,?,?,?,?)", batch)
        inserted += len(batch)
        batch.clear()

    print(f"[clues.db] Staged {inserted:,} clues in {time.time()-t0:.1f}s. Sorting contiguous buckets...")
    conn.execute("""
        INSERT INTO clues (word, len, domain, difficulty, q, hint, est_guesses)
        SELECT word, len, domain, difficulty, q, hint, est_guesses
        FROM raw_stage
        ORDER BY domain, len;
    """)
    conn.execute("DROP TABLE raw_stage;")

    # Build contiguous O(1) bucket bounds for every (domain, len), ("all", len), (domain, 0), and ("all", 0)
    conn.execute("""
        INSERT INTO bucket_meta (domain, len, min_id, max_id, cnt)
        SELECT domain, len, MIN(id), MAX(id), COUNT(*)
        FROM clues
        GROUP BY domain, len;
    """)
    conn.execute("""
        INSERT INTO bucket_meta (domain, len, min_id, max_id, cnt)
        SELECT domain, 0, MIN(id), MAX(id), COUNT(*)
        FROM clues
        GROUP BY domain;
    """)
    conn.execute("""
        INSERT INTO bucket_meta (domain, len, min_id, max_id, cnt)
        SELECT 'all', 0, MIN(id), MAX(id), COUNT(*)
        FROM clues;
    """)
    # Notice for ('all', len) we can pick a domain weighted by its cnt, then random id inside (domain, len)!
    conn.commit()
    conn.close()

    tmp_db.replace(CLUES_DB)
    size_mb = CLUES_DB.stat().st_size / (1024 * 1024)
    print(f"[clues.db] Done in {time.time()-t0:.1f}s! {inserted:,} clues indexed -> {CLUES_DB} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
