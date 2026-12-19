#!/usr/bin/env python3
"""
Craftclue — Builds Encrypted Vault (`data/clues_vault.ccv`) & Obfuscated Browser Fallback (`js/vault_pack.js`)
Ensures zero plaintext question/answer datasets are committed to the public GitHub repo,
while keeping both `python server.py` and offline `index.html` immediately runnable!
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vault import VAULT_PATH, open_vault, seal_vault

RAW_JS_FILES = [
    "dataset_a.js",
    "dataset_b.js",
    "dataset_world_46.js",
    "dataset_world_78.js",
    "dataset_wiki.js",
    "dataset_massive.js",
]

ALL_DOMAINS = [
    "ai", "python", "cyber", "physics", "chemistry", "space", "biology",
    "medical", "math", "engineering", "finance", "law", "history", "geo",
    "psych", "literature", "arts", "music", "sports", "food",
]


def _load_js_packs() -> list[dict]:
    seen = set()
    rows = []
    for fname in RAW_JS_FILES:
        p = ROOT / "js" / fname
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        arr = json.loads(txt[txt.index("["):txt.rindex("]") + 1])
        for r in arr:
            w = str(r.get("word", "")).upper().strip()
            q = str(r.get("q", "")).strip()
            if not (4 <= len(w) <= 8 and w.isalpha() and q and q != "invalid"):
                continue
            if w in seen:
                continue
            seen.add(w)
            rows.append({
                "word": w,
                "len": len(w),
                "domain": r.get("domain", "history"),
                "tags": r.get("tags", [r.get("domain", "history")]),
                "difficulty": int(r.get("difficulty", 1)),
                "q": q,
                "def": str(r.get("def", "")),
                "hint": str(r.get("hint", "")),
                "code": str(r.get("code", "")),
            })
    return rows


def main() -> None:
    base_rows = _load_js_packs()
    seen_words = {r["word"] for r in base_rows}

    # Enrich vault up to 10,000 balanced clues from massive_all.jsonl if available (~400 KB encrypted!)
    massive_p = ROOT / "gpu_pipeline" / "data" / "massive_all.jsonl"
    dom_counts = {}
    for r in base_rows:
        dom_counts[r["domain"]] = dom_counts.get(r["domain"], 0) + 1

    if massive_p.exists():
        with massive_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(base_rows) >= 10000:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                w = str(r.get("word", "")).upper().strip()
                dom = str(r.get("domain", "history"))
                if not (4 <= len(w) <= 8 and w.isalpha()) or w in seen_words:
                    continue
                if dom_counts.get(dom, 0) >= 500:
                    continue
                seen_words.add(w)
                dom_counts[dom] = dom_counts.get(dom, 0) + 1
                base_rows.append({
                    "word": w,
                    "len": len(w),
                    "domain": dom,
                    "tags": r.get("tags", [dom]),
                    "difficulty": int(r.get("difficulty", 1)),
                    "q": str(r.get("q", "")),
                    "def": str(r.get("def", "")),
                    "hint": str(r.get("hint", "")),
                    "code": str(r.get("code", "")),
                })

    # 1. Seal server-side authenticated encrypted vault (.ccv)
    vault_bytes = seal_vault(base_rows, VAULT_PATH)
    verified = open_vault(VAULT_PATH)
    assert len(verified) == len(base_rows), "Vault round-trip mismatch!"
    print(f"[vault] Sealed & verified {len(verified):,} clues -> {VAULT_PATH} ({vault_bytes/1024:.1f} KB)")

    # 2. Build compact obfuscated browser fallback pack (first 3,792 clues) so offline file:// works
    # without exposing readable JSON arrays in the repo (server.py stubs this route to empty!)
    browser_rows = base_rows[:3792]
    raw_json = json.dumps(browser_rows, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    # Deterministic synchronous 32-bit PRNG (Mulberry32) XOR keystream over UTF-8 bytes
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

    obf2 = mulberry_xor(raw_json)
    b64_2 = base64.b64encode(obf2).decode("ascii")
    # Split into 120-char lines so diff/git stay neat
    chunks = [b64_2[i:i + 120] for i in range(0, len(b64_2), 120)]
    js_code = (
        "/* Craftclue Protected Runtime Pack (stubbed empty by server.py in live mode) */\n"
        "(function(g){\n"
        "  'use strict';\n"
        "  var payload = [\n    '" + "',\n    '".join(chunks) + "'\n  ].join('');\n"
        "  try {\n"
        "    var bin = atob(payload), s = 0x5F3759DF >>> 0, out = new Uint8Array(bin.length);\n"
        "    for (var i = 0; i < bin.length; i++) {\n"
        "      s = (s + 0x6D2B79F5) >>> 0;\n"
        "      var t = Math.imul(s ^ (s >>> 15), 1 | s) >>> 0;\n"
        "      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) >>> 0;\n"
        "      var k = ((t ^ (t >>> 14)) >>> (8 * (i & 3))) & 0xFF;\n"
        "      out[i] = bin.charCodeAt(i) ^ k;\n"
        "    }\n"
        "    var jsonStr = new TextDecoder().decode(out);\n"
        "    g.TOKENLE_DATASET_A = JSON.parse(jsonStr);\n"
        "  } catch (_e) { g.TOKENLE_DATASET_A = []; }\n"
        "})(window);\n"
    )
    js_path = ROOT / "js" / "vault_pack.js"
    js_path.write_text(js_code, encoding="utf-8")
    print(f"[vault] Wrote protected offline pack ({len(browser_rows):,} clues) -> {js_path} ({js_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
