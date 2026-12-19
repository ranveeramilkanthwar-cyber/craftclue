#!/usr/bin/env python3
"""
Craftclue — Multi-Million-Row Streaming Sharded Dataset Pipeline
----------------------------------------------------------------
Streams multiple open Hugging Face datasets directly into fixed-size
JSONL shards (bounded RAM — works cleanly even for multi-million-row runs!)
without loading the full corpus into memory:
  - local massive_all.jsonl (70,075+ Jeopardy + curated clues)
  - allenai/sciq            (13,679 science Q&As)
  - allenai/openbookqa      (5,957 science Q&As)
  - wikimedia/wikipedia     (20231101.en streaming encyclopedia clues)
  - mandarjoshi/trivia_qa   (rc.nocontext streaming trivia clues)

Usage:
    python gpu_pipeline/build_scale_dataset.py --target-rows 250000 --shard-size 50000
    (Supports arbitrary --target-rows up to 10,000,000 if supplying external JSONL shards.)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterator, Optional

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SHARD_DIR = DATA_DIR / "shards"


class ShardWriter:
    def __init__(self, out_dir: Path, shard_size: int = 50000):
        self.out_dir = out_dir
        self.shard_size = shard_size
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_idx = 0
        self.count_in_shard = 0
        self.total = 0
        self._fh = None

    def _open_next(self) -> None:
        if self._fh:
            self._fh.close()
        path = self.out_dir / f"shard_{self.shard_idx:04d}.jsonl"
        self._fh = path.open("w", encoding="utf-8")
        self.shard_idx += 1
        self.count_in_shard = 0

    def write(self, row: dict) -> None:
        if self._fh is None or self.count_in_shard >= self.shard_size:
            self._open_next()
        self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.count_in_shard += 1
        self.total += 1

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def iter_local_massive() -> Iterator[dict]:
    p = DATA_DIR / "massive_all.jsonl"
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def iter_hf_sciq() -> Iterator[dict]:
    from datasets import load_dataset
    for split in ("train", "validation", "test"):
        ds = load_dataset("allenai/sciq", split=split, streaming=True)
        for row in ds:
            ans = str(row.get("correct_answer", "")).strip()
            if not re.fullmatch(r"[A-Za-z]{4,8}", ans):
                continue
            word = ans.upper()
            q = str(row.get("question", "")).strip()
            if len(q) < 18 or re.search(rf"\b{word}\b", q, re.I):
                continue
            yield {
                "word": word,
                "domain": "physics",
                "difficulty": 2 if len(word) >= 7 else 1,
                "q": q,
                "def": str(row.get("support", "") or q)[:180],
                "hint": f"{len(word)} letters, starts with '{word[0]}'.",
            }


def iter_hf_triviaqa() -> Iterator[dict]:
    from datasets import load_dataset
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train", streaming=True)
    for row in ds:
        ans_obj = row.get("answer") or {}
        ans = str(ans_obj.get("value", "")).strip()
        ans = re.sub(r"^(the|a|an)\s+", "", ans, flags=re.I).strip()
        if not re.fullmatch(r"[A-Za-z]{4,8}", ans):
            continue
        word = ans.upper()
        q = str(row.get("question", "")).strip()
        if not (18 <= len(q) <= 220) or re.search(rf"\b{word}\b", q, re.I):
            continue
        yield {
            "word": word,
            "domain": "history",
            "difficulty": 2 if len(word) >= 7 else 1,
            "q": q,
            "def": q[:180],
            "hint": f"{len(word)} letters, starts with '{word[0]}'.",
        }


def iter_hf_wikipedia(max_scan: int = 400000) -> Iterator[dict]:
    from gpu_pipeline.download_wikipedia import build_clue
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    for idx, row in enumerate(ds):
        if idx >= max_scan:
            break
        clue = build_clue(str(row.get("title", "")).strip(), str(row.get("text", "")))
        if clue:
            yield clue


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sharded streaming Craftclue dataset")
    parser.add_argument("--target-rows", type=int, default=250000)
    parser.add_argument("--shard-size", type=int, default=50000)
    parser.add_argument("--with-hf", action="store_true", help="Also stream SciQ, TriviaQA, and Wikipedia from Hugging Face")
    args = parser.parse_args()

    writer = ShardWriter(SHARD_DIR, shard_size=args.shard_size)
    seen = set()

    def consume(iterator: Iterator[dict], label: str) -> None:
        added = 0
        for row in iterator:
            if writer.total >= args.target_rows:
                break
            w = str(row.get("word", "")).upper()
            q = str(row.get("q", ""))
            sig = hash((w, q[:40]))
            if sig in seen:
                continue
            seen.add(sig)
            writer.write(row)
            added += 1
        print(f"[scale] {label}: +{added:,} (total={writer.total:,})")

    consume(iter_local_massive(), "local massive_all.jsonl")

    if args.with_hf and writer.total < args.target_rows:
        for fn, lbl in ((iter_hf_sciq, "allenai/sciq"), (iter_hf_triviaqa, "trivia_qa"), (iter_hf_wikipedia, "wikipedia")):
            if writer.total >= args.target_rows:
                break
            try:
                consume(fn(), lbl)
            except Exception as exc:
                print(f"[scale] skipped {lbl}: {exc}")

    writer.close()
    print(f"\n[scale] Done! Wrote {writer.total:,} sharded rows across {writer.shard_idx} shard(s) in {SHARD_DIR}")


if __name__ == "__main__":
    main()
