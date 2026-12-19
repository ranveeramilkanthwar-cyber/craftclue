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
            dom = str(r.get("domain", "history"))
            if dom not in ALL_DOMAINS:
                dom = "physics" if dom == "science" else "history"
            rows.append({
                "word": w,
                "len": len(w),
                "domain": dom,
                "tags": r.get("tags", [dom]),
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

    dom_counts = {}
    for r in base_rows:
        dom_counts[r["domain"]] = dom_counts.get(r["domain"], 0) + 1

    # Enrich vault up to 200,000 balanced clues across all 20 domains & 4-8 lengths
    # (draws from massive_all.jsonl + shards_10m while staying ~14-18 MB encrypted on GitHub main!)
    massive_p = ROOT / "gpu_pipeline" / "data" / "massive_all.jsonl"
    if massive_p.exists():
        with massive_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(base_rows) >= 200000:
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
                if dom not in ALL_DOMAINS:
                    dom = "history"
                if not (4 <= len(w) <= 8 and w.isalpha()) or w in seen_words:
                    continue
                if dom_counts.get(dom, 0) >= 10000:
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

    shard_dir = ROOT / "gpu_pipeline" / "data" / "shards_10m"
    if shard_dir.exists() and len(base_rows) < 200000:
        for sp in sorted(shard_dir.glob("train_*.jsonl")):
            if len(base_rows) >= 200000:
                break
            with sp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if len(base_rows) >= 200000:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    w = str(r.get("w", "")).upper().strip()
                    d_idx = int(r.get("d", 12))
                    dom = ALL_DOMAINS[d_idx] if 0 <= d_idx < len(ALL_DOMAINS) else "history"
                    if not (4 <= len(w) <= 8 and w.isalpha()) or w in seen_words:
                        continue
                    if dom_counts.get(dom, 0) >= 10000:
                        continue
                    q_txt = str(r.get("q", "")).strip()
                    if not q_txt or len(q_txt) < 8:
                        continue
                    y = float(r.get("y", 3.0))
                    diff = 3 if y >= 3.8 else 2 if y >= 2.6 else 1
                    seen_words.add(w)
                    dom_counts[dom] = dom_counts.get(dom, 0) + 1
                    base_rows.append({
                        "word": w,
                        "len": len(w),
                        "domain": dom,
                        "tags": [dom],
                        "difficulty": diff,
                        "q": q_txt,
                        "def": "",
                        "hint": "",
                        "code": "",
                        "est": round(y, 2),
                    })

    # Optional: batch-score all clues on trained RTX 5050 CraftclueTurboNet GPU checkpoint!
    ckpt_p = ROOT / "gpu_pipeline" / "checkpoints" / "tokenle_best.pt"
    if ckpt_p.exists():
        try:
            import torch
            from gpu_pipeline.dataset_builder import compute_features, tokenize_text
            from gpu_pipeline.train_gpu_turbo import CraftclueTurboNet

            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(ckpt_p, map_location=dev, weights_only=True)
            if ckpt.get("arch") == "CraftclueTurboNet":
                net = CraftclueTurboNet(**ckpt["config"]).to(dev)
                net.load_state_dict(ckpt["model_state"])
                net.eval()
                cv = ckpt["vocab"]["chars"]
                wv = ckpt["vocab"]["words"]
                bs = 2048
                with torch.no_grad():
                    for start in range(0, len(base_rows), bs):
                        chunk = base_rows[start:start + bs]
                        ch_l, tk_l, mk_l, st_l = [], [], [], []
                        for item in chunk:
                            w = item["word"]
                            ch = [cv.get(c, 0) for c in w[:8]] + [0] * (8 - min(8, len(w)))
                            tk = [wv.get(t, 1) for t in tokenize_text(item["q"])[:24]] or [1]
                            mk = [1.0] * len(tk) + [0.0] * (24 - len(tk))
                            tk += [0] * (24 - len(tk))
                            ft = compute_features(w, item["q"], int(item["difficulty"]))
                            ch_l.append(ch)
                            tk_l.append(tk)
                            mk_l.append(mk)
                            st_l.append([ft["lenNorm"], ft["uniqueRatio"], ft["vowelRatio"], ft["rarity"], ft["clueLenNorm"]])
                        pg, _ = net(
                            torch.tensor(ch_l, dtype=torch.long, device=dev),
                            torch.tensor(tk_l, dtype=torch.long, device=dev),
                            torch.tensor(mk_l, dtype=torch.float32, device=dev),
                            torch.tensor(st_l, dtype=torch.float32, device=dev),
                        )
                        preds = pg.tolist()
                        for item, val in zip(chunk, preds):
                            item["est"] = round(max(1.0, min(6.0, float(val))), 2)
                print(f"[vault] GPU-scored all {len(base_rows):,} clues using CraftclueTurboNet on {dev}!")
        except Exception as exc:
            print(f"[vault] Skipped GPU pre-scoring ({exc})")

    # 1. Seal server-side authenticated encrypted vault (.ccv)
    vault_bytes = seal_vault(base_rows, VAULT_PATH)
    verified = open_vault(VAULT_PATH)
    assert len(verified) == len(base_rows), "Vault round-trip mismatch!"
    print(f"[vault] Sealed & verified {len(verified):,} clues -> {VAULT_PATH} ({vault_bytes/1024:.1f} KB)")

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

    def pack_compact(r: dict) -> dict:
        c = {"word": r["word"], "domain": r["domain"], "difficulty": r["difficulty"], "q": r["q"]}
        if "est" in r:
            c["est"] = r["est"]
        if r.get("def"):
            c["def"] = r["def"]
        if r.get("hint"):
            c["hint"] = r["hint"]
        if r.get("code"):
            c["code"] = r["code"]
        return c

    # 2. Write tiny instant-boot starter pack (600 clues = 30/domain -> ~45 KB for <0.3s GitHub Pages load!)
    pack_counts = {}
    starter_rows = []
    seen_starter = set()
    for r in base_rows:
        d = r["domain"]
        if pack_counts.get(d, 0) >= 30:
            continue
        pack_counts[d] = pack_counts.get(d, 0) + 1
        seen_starter.add(r["word"])
        starter_rows.append(pack_compact(r))

    raw_json = json.dumps(starter_rows, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    b64_2 = base64.b64encode(mulberry_xor(raw_json)).decode("ascii")
    chunks = [b64_2[i:i + 120] for i in range(0, len(b64_2), 120)]
    js_code = (
        "/* Craftclue Instant Starter Pack (stubbed empty by server.py in live mode) */\n"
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
        "    g.TOKENLE_DATASET_A = JSON.parse(new TextDecoder().decode(out));\n"
        "  } catch (_e) { g.TOKENLE_DATASET_A = []; }\n"
        "})(window);\n"
    )
    js_path = ROOT / "js" / "vault_pack.js"
    js_path.write_text(js_code, encoding="utf-8")
    print(f"[vault] Wrote instant bootstrap pack ({len(starter_rows):,} clues) -> {js_path} ({js_path.stat().st_size/1024:.1f} KB)")

    # 3. Write compressed + XOR-obfuscated progressive web chunks (remaining ~112k GPU-scored clues in 8 chunks!)
    import zlib
    web_dir = ROOT / "data" / "web_chunks"
    web_dir.mkdir(parents=True, exist_ok=True)
    for old in web_dir.glob("*.ccw"):
        old.unlink()

    rest_rows = [pack_compact(r) for r in base_rows if r["word"] not in seen_starter]
    chunk_size = max(1, (len(rest_rows) + 7) // 8)
    chunk_meta = []
    for idx, i in enumerate(range(0, len(rest_rows), chunk_size)):
        part = rest_rows[i:i + chunk_size]
        comp = zlib.compress(json.dumps(part, separators=(",", ":"), ensure_ascii=False).encode("utf-8"), level=9)
        enc = mulberry_xor(comp)
        fname = f"chunk_{idx}.ccw"
        (web_dir / fname).write_bytes(enc)
        chunk_meta.append({"file": fname, "count": len(part), "bytes": len(enc)})
    (web_dir / "manifest.json").write_text(json.dumps({"total": len(base_rows), "chunks": chunk_meta}, indent=2), encoding="utf-8")
    tot_kb = sum(c["bytes"] for c in chunk_meta) / 1024.0
    print(f"[vault] Wrote {len(chunk_meta)} compressed web chunks ({len(rest_rows):,} GPU-scored clues, {tot_kb:.1f} KB total) -> {web_dir}")


if __name__ == "__main__":
    main()
