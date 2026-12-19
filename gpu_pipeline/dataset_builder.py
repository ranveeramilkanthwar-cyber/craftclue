#!/usr/bin/env python3
"""
Tokenle World — Dataset Builder & Feature Extractor for GPU Training
--------------------------------------------------------------------
Single source of truth: parses all 4 JS dataset files directly, validates
lengths (4..8), deduplicates, detects answer leaks, computes linguistic +
Wordle entropy difficulty features, and writes stratified train/val/test
JSONL splits plus vocab.json under gpu_pipeline/data/.

Optional: pass --merge-jsonl <file> to mix in your own massive external
JSONL question dataset (fields: word, domain, q, def, difficulty).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"

ALL_DOMAINS = [
    "ai", "python", "cyber", "physics", "chemistry", "space", "biology",
    "medical", "math", "engineering", "finance", "law", "history", "geo",
    "psych", "literature", "arts", "music", "sports", "food",
]

LETTER_FREQ = {
    "E": 12.7, "T": 9.1, "A": 8.2, "O": 7.5, "I": 7.0, "N": 6.7, "S": 6.3,
    "H": 6.1, "R": 6.0, "D": 4.3, "L": 4.0, "C": 2.8, "U": 2.8, "M": 2.4,
    "W": 2.4, "F": 2.2, "G": 2.0, "Y": 2.0, "P": 1.9, "B": 1.5, "V": 1.0,
    "K": 0.8, "J": 0.15, "X": 0.15, "Q": 0.10, "Z": 0.07,
}

SPACE_WORDS = {"ORBIT", "SOLAR", "LUNAR", "STARS", "COMET", "EARTH", "VENUS", "PLUTO", "SPACE"}
CHEM_WORDS = {"ATOMS", "ARGON", "XENON", "BORON", "ACIDS", "BASES", "METAL", "STEEL", "OZONE"}


def normalize_domain(raw: str, word: str) -> str:
    if raw in ALL_DOMAINS:
        return raw
    if raw == "science":
        if word in SPACE_WORDS:
            return "space"
        if word in CHEM_WORDS:
            return "chemistry"
        return "physics"
    return "geo"


def parse_js_array(path: Path) -> List[dict]:
    text = path.read_text(encoding="utf-8")
    start = text.index("[")
    end = text.rindex("]") + 1
    return json.loads(text[start:end])


def tokenize_text(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def compute_features(word: str, clue: str, base_diff: int) -> Dict[str, float]:
    n = len(word)
    unique_ratio = len(set(word)) / max(1, n)
    vowels = sum(1 for ch in word if ch in "AEIOU") / max(1, n)
    avg_freq = sum(LETTER_FREQ.get(ch, 0.5) for ch in word) / max(1, n)
    rarity = max(0.0, 1.0 - (avg_freq / 9.0))
    clue_len = min(1.0, len(tokenize_text(clue)) / 24.0)
    # Estimated expected guesses target (1.2..5.5) calibrated from difficulty + rarity + length
    est_guesses = (
        1.65
        + 0.72 * (base_diff - 1)
        + 0.24 * (n - 4)
        + 0.85 * rarity
        + 0.35 * (1.0 - unique_ratio)
        - 0.22 * clue_len
    )
    est_guesses = max(1.2, min(5.8, est_guesses))
    return {
        "lenNorm": (n - 4.0) / 4.0,
        "uniqueRatio": round(unique_ratio, 4),
        "vowelRatio": round(vowels, 4),
        "rarity": round(rarity, 4),
        "clueLenNorm": round(clue_len, 4),
        "estGuesses": round(est_guesses, 4),
    }


def load_all_records(extra_jsonl: Optional[Path] = None) -> List[dict]:
    sources = ["dataset_a.js", "dataset_b.js", "dataset_world_46.js", "dataset_world_78.js", "dataset_wiki.js"]
    raw: List[dict] = []
    for name in sources:
        p = ROOT / "js" / name
        if p.exists():
            raw.extend(parse_js_array(p))

    if extra_jsonl and extra_jsonl.exists():
        with extra_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    raw.append(json.loads(line))

    seen_pair = set()
    records: List[dict] = []
    leaks = 0
    for item in raw:
        word = str(item.get("word", "")).upper().strip()
        if not re.fullmatch(r"[A-Z]{4,8}", word):
            continue
        q = str(item.get("q", "")).strip()
        if not q or q == "invalid":
            continue
        sig = (word, q[:48].lower())
        if sig in seen_pair:
            continue
        seen_pair.add(sig)

        dom = normalize_domain(str(item.get("domain", "geo")), word)
        diff = int(item.get("difficulty", 1))
        diff = max(1, min(3, diff))
        if re.search(re.escape(word), q, flags=re.IGNORECASE):
            q = re.sub(re.escape(word), "_" * len(word), q, flags=re.IGNORECASE)
            leaks += 1

        feats = compute_features(word, q, diff)
        records.append({
            "word": word,
            "len": len(word),
            "domain": dom,
            "domainId": ALL_DOMAINS.index(dom),
            "difficulty": diff,
            "q": q,
            "def": str(item.get("def", "")),
            "hint": str(item.get("hint", "")),
            "code": str(item.get("code", "")),
            "features": feats,
            "targetGuesses": feats["estGuesses"],
        })

    if leaks:
        print(f"[builder] Auto-masked {leaks} clue(s) that contained the answer word.")
    return records


def build_vocab(records: List[dict], max_words: int = 4096) -> Dict[str, int]:
    counter: Counter = Counter()
    for r in records:
        counter.update(tokenize_text(r["q"] + " " + r["def"]))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for tok, _ in counter.most_common(max_words - 2):
        vocab[tok] = len(vocab)
    return vocab


def write_jsonl(path: Path, rows: List[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Tokenle World GPU training dataset")
    parser.add_argument("--merge-jsonl", type=Path, default=None, help="Optional extra JSONL dataset to merge")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    records = load_all_records(args.merge_jsonl)
    # Group-split by answer word so val/test test genuine generalization (no spelling leakage!)
    unique_words = sorted({r["word"] for r in records})
    rng = random.Random(args.seed)
    rng.shuffle(unique_words)
    nw = len(unique_words)
    train_words = set(unique_words[: int(nw * 0.8)])
    val_words = set(unique_words[int(nw * 0.8) : int(nw * 0.9)])
    train_rows = [r for r in records if r["word"] in train_words]
    val_rows = [r for r in records if r["word"] in val_words]
    test_rows = [r for r in records if r["word"] not in train_words and r["word"] not in val_words]
    n = len(records)

    vocab = build_vocab(train_rows, max_words=16384)
    char_vocab = {chr(c): i + 1 for i, c in enumerate(range(ord("A"), ord("Z") + 1))}
    char_vocab["<PAD>"] = 0

    write_jsonl(DATA_DIR / "all_words.jsonl", records)
    write_jsonl(DATA_DIR / "train.jsonl", train_rows)
    write_jsonl(DATA_DIR / "val.jsonl", val_rows)
    write_jsonl(DATA_DIR / "test.jsonl", test_rows)
    (DATA_DIR / "vocab.json").write_text(
        json.dumps({"words": vocab, "chars": char_vocab, "domains": ALL_DOMAINS}, indent=2),
        encoding="utf-8",
    )

    by_len = Counter(r["len"] for r in records)
    by_dom = Counter(r["domain"] for r in records)
    print(f"\n[builder] Built {n:,} unique clues ({nw:,} unique words) -> train={len(train_rows):,}, val={len(val_rows):,}, test={len(test_rows):,}")
    print(f"[builder] Vocab size: {len(vocab)} tokens | Saved to {DATA_DIR}")
    print("[builder] By letter length:", dict(sorted(by_len.items())))
    print("[builder] By field:", dict(by_dom.most_common()))


if __name__ == "__main__":
    main()
