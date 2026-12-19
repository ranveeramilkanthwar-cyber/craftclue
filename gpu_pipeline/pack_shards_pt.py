#!/usr/bin/env python3
"""
Craftclue — Ultra-Low-RAM Parallel Binary Tensor Shard Packer
--------------------------------------------------------------
Uses multi-core worker processes WITHOUT importing PyTorch in child workers
(~15 MB per worker instead of loading CUDA DLLs per process!), then packs
into compact binary `.pt` shards (`~285 MB` total for 4.18M+ rows).
"""

from __future__ import annotations

import array
import json
import os
import re
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple

PIPE_DIR = Path(__file__).resolve().parent
SRC_DIR = PIPE_DIR / "data" / "shards_10m"
OUT_DIR = PIPE_DIR / "data" / "shards_pt"
TOK_RE = re.compile(r"[a-z0-9]+")

_WORKER_VOCAB = None
_WORKER_CHARS = None


def _init_worker(word_vocab: dict, char_vocab: dict) -> None:
    global _WORKER_VOCAB, _WORKER_CHARS
    _WORKER_VOCAB = word_vocab
    _WORKER_CHARS = char_vocab


def _pack_one_worker(args: Tuple[str, str]) -> Tuple[str, str, int, float]:
    """Tokenize one JSONL shard into flat binary `.raw` buffers using pure stdlib (~20 MB RAM)."""
    src_str, raw_str = args
    src = Path(src_str)
    t0 = time.time()

    wv = _WORKER_VOCAB
    cv = _WORKER_CHARS
    find_toks = TOK_RE.findall

    chars_b = bytearray()
    toks_a = array.array("h")      # int16
    structs_a = array.array("f")   # float32 (cast to fp16 in parent)
    yg_a = array.array("f")
    yd_b = bytearray()
    n = 0

    with src.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line:
                continue
            r = json.loads(line)
            w = r["w"]
            for i in range(8):
                chars_b.append(cv.get(w[i], 0) if i < len(w) else 0)

            toks = find_toks(r["q"].lower())
            nt = min(24, len(toks))
            if nt == 0:
                toks_a.append(1)
                nt = 1
            else:
                for i in range(nt):
                    toks_a.append(wv.get(toks[i], 1))
            for _ in range(24 - nt):
                toks_a.append(0)

            structs_a.extend(r["f"])
            yg_a.append(r["y"])
            yd_b.append(r["d"])
            n += 1

    with open(raw_str, "wb") as out:
        out.write(struct.pack("<Q", n))
        out.write(chars_b)
        out.write(toks_a.tobytes())
        out.write(structs_a.tobytes())
        out.write(yg_a.tobytes())
        out.write(yd_b)

    return src.name, raw_str, n, round(time.time() - t0, 1)


def _raw_to_pt(raw_path: Path, pt_path: Path) -> None:
    import torch

    data = raw_path.read_bytes()
    n = struct.unpack_from("<Q", data, 0)[0]
    off = 8
    c_sz = n * 8
    t_sz = n * 24 * 2
    s_sz = n * 5 * 4
    y_sz = n * 4
    d_sz = n

    chars = torch.frombuffer(bytearray(data[off:off + c_sz]), dtype=torch.uint8).view(n, 8)
    off += c_sz
    toks = torch.frombuffer(bytearray(data[off:off + t_sz]), dtype=torch.int16).view(n, 24)
    off += t_sz
    struct_t = torch.frombuffer(bytearray(data[off:off + s_sz]), dtype=torch.float32).view(n, 5).half()
    off += s_sz
    yg = torch.frombuffer(bytearray(data[off:off + y_sz]), dtype=torch.float32).clone().half()
    off += y_sz
    yd = torch.frombuffer(bytearray(data[off:off + d_sz]), dtype=torch.uint8).clone()

    torch.save({"chars": chars, "toks": toks, "struct": struct_t, "yg": yg, "yd": yd}, pt_path)
    raw_path.unlink(missing_ok=True)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((SRC_DIR / "vocab.json").read_text(encoding="utf-8"))
    manifest = json.loads((SRC_DIR / "manifest.json").read_text(encoding="utf-8"))

    files = list(manifest["trainShards"]) + ["val.jsonl", "test.jsonl"]
    jobs = [(str(SRC_DIR / f), str(OUT_DIR / f.replace(".jsonl", ".raw"))) for f in files if (SRC_DIR / f).exists()]

    n_workers = min(6, max(2, os.cpu_count() or 4))
    print(f"[pack] Tokenizing {len(jobs)} shards across {n_workers} lightweight CPU workers...", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(vocab["words"], vocab["chars"])) as ex:
        for name, raw_str, n_rows, dt in ex.map(_pack_one_worker, jobs):
            raw_p = Path(raw_str)
            pt_p = raw_p.with_suffix(".pt")
            _raw_to_pt(raw_p, pt_p)
            print(f"[pack] {name} -> {n_rows:,} rows -> {pt_p.name} ({dt}s)", flush=True)

    (OUT_DIR / "vocab.json").write_text(json.dumps(vocab, separators=(",", ":")), encoding="utf-8")
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_mb = sum(p.stat().st_size for p in OUT_DIR.glob("*.pt")) / (1024 * 1024)
    print(f"[pack] DONE in {time.time()-t0:.1f}s! Packed size: {total_mb:.1f} MB -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
