#!/usr/bin/env python3
"""
Craftclue — Compact 4.38M-Clue Chunked Vault Builder
-----------------------------------------------------
Streams ALL 4,382,035 clues from `gpu_pipeline/data/clues.db` (ordered by
`(domain, len)`) into ~80 compact zlib(level=9) + Mulberry32 XOR `.ccw` chunks
inside `data/web_chunks/` (~72 MB total, <2 MB per chunk), shared cleanly by:
  1. `https://ranveeramilkanthwar-cyber.github.io/craftclue/` (on-demand browser streaming)
  2. Fresh clones of GitHub `main` running `python server.py`
"""

from __future__ import annotations

import json
import sqlite3
import time
import zlib
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
CLUES_DB = ROOT / "gpu_pipeline" / "data" / "clues.db"
VAULT_OLD = ROOT / "data" / "clues_vault.ccv"
OUT_DIR = ROOT / "data" / "web_chunks"

ALL_DOMAINS = [
    "ai", "python", "cyber", "physics", "chemistry", "space", "biology",
    "medical", "math", "engineering", "finance", "law", "history", "geo",
    "psych", "literature", "arts", "music", "sports", "food",
]
MAX_ROWS_PER_CHUNK = 60000


def mulberry_xor(buf: bytes, seed: int = 0x5F3759DF) -> bytes:
    s = seed & 0xFFFFFFFF
    out = bytearray(len(buf))
    for i, byte_val in enumerate(buf):
        s = (s + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((s ^ (s >> 15)) * (1 | s)) & 0xFFFFFFFF
        t = (t + ((t ^ (t >> 7)) * (61 | t))) & 0xFFFFFFFF
        k = ((t ^ (t >> 14)) >> (8 * (i & 3))) & 0xFF
        out[i] = byte_val ^ k
    return bytes(out)


def flush_chunk(idx: int, dom: str, lens: set[int], lines: List[str], chunk_meta: List[dict]) -> None:
    if not lines:
        return
    raw = "\n".join(lines).encode("utf-8")
    comp = zlib.compress(raw, level=9)
    enc = mulberry_xor(comp)
    fname = f"c_{idx:03d}_{dom}.ccw"
    (OUT_DIR / fname).write_bytes(enc)
    chunk_meta.append({
        "file": fname,
        "domain": dom,
        "lens": sorted(lens),
        "count": len(lines),
        "bytes": len(enc),
    })


def main() -> None:
    assert CLUES_DB.exists(), f"Missing {CLUES_DB}"
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.ccw"):
        old.unlink()
    if VAULT_OLD.exists():
        VAULT_OLD.unlink()

    conn = sqlite3.connect(f"file:{CLUES_DB.as_posix()}?mode=ro", uri=True)
    counts: Dict[str, Dict[str, int]] = {"all": {"random": 0, "4": 0, "5": 0, "6": 0, "7": 0, "8": 0}}
    for d in ALL_DOMAINS:
        counts[d] = {"random": 0, "4": 0, "5": 0, "6": 0, "7": 0, "8": 0}

    for r in conn.execute("SELECT domain, len, cnt FROM bucket_meta"):
        d, l, cnt = r[0], int(r[1]), int(r[2])
        if d in counts:
            key = "random" if l == 0 else str(l)
            counts[d][key] = cnt
            if l > 0:
                counts["all"][key] += cnt
        elif d == "all" and l == 0:
            counts["all"]["random"] = cnt

    chunk_meta: List[dict] = []
    cur_dom = None
    cur_lines: List[str] = []
    cur_lens: set[int] = set()
    chunk_idx = 0
    total_rows = 0

    for word, ln, dom, diff, est, q in conn.execute(
        "SELECT word, len, domain, difficulty, est_guesses, q FROM clues ORDER BY id"
    ):
        clean_q = str(q).replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
        if not clean_q:
            continue
        if cur_dom is not None and (dom != cur_dom or len(cur_lines) >= MAX_ROWS_PER_CHUNK):
            flush_chunk(chunk_idx, cur_dom, cur_lens, cur_lines, chunk_meta)
            chunk_idx += 1
            cur_lines.clear()
            cur_lens.clear()

        cur_dom = dom
        cur_lens.add(int(ln))
        cur_lines.append(f"{word}\t{dom}\t{int(diff)}\t{float(est):.2f}\t{clean_q}")
        total_rows += 1

    if cur_lines and cur_dom is not None:
        flush_chunk(chunk_idx, cur_dom, cur_lens, cur_lines, chunk_meta)

    conn.close()
    total_bytes = sum(c["bytes"] for c in chunk_meta)
    manifest = {
        "format": "tsv5-zlib-xor",
        "total": total_rows,
        "counts": counts,
        "totalBytes": total_bytes,
        "chunks": chunk_meta,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    print(f"[chunks-4.38m] Packed {total_rows:,} clues into {len(chunk_meta)} chunks ({total_bytes/(1024*1024):.1f} MB total) in {time.time()-t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
