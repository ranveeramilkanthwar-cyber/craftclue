#!/usr/bin/env python3
"""
Craftclue — Ultra-Low-RAM Streaming 10M+ Shard Builder
-------------------------------------------------------
Streams:
  1. gpu_pipeline/data/massive_all.jsonl   (70,072 Jeopardy! + curated clues)
  2. gpu_pipeline/data/raw/cqa_train.csv   (~6.4M+ CrosswordQA clues)
  3. gpu_pipeline/data/raw/cqa_valid.csv   (CrosswordQA validation clues)
  4. gpu_pipeline/data/raw/mcw_clues.csv   (~6.04M more_crosswords clues)

Memory guarantee:
  Uses a FIXED 64 MB Bloom filter (536M bits) for deduplication +
  streams 1 row at a time straight into disk shards. Peak RAM < 140 MB
  even across 10,000,000+ rows!

Leak-free split:
  Assigns every clue strictly by hash(answer_word) % 20:
    0..17 (90%) -> train shards (250k rows/shard)
    18     (5%) -> val.jsonl
    19     (5%) -> test.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

csv.field_size_limit(min(sys.maxsize, 10_000_000))

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = DATA_DIR / "raw"
SHARD_DIR = DATA_DIR / "shards_10m"

ALL_DOMAINS = [
    "ai", "python", "cyber", "physics", "chemistry", "space", "biology",
    "medical", "math", "engineering", "finance", "law", "history", "geo",
    "psych", "literature", "arts", "music", "sports", "food",
]
DOM_TO_ID = {d: i for i, d in enumerate(ALL_DOMAINS)}

LETTER_FREQ = {
    "E": 12.7, "T": 9.1, "A": 8.2, "O": 7.5, "I": 7.0, "N": 6.7, "S": 6.3,
    "H": 6.1, "R": 6.0, "D": 4.3, "L": 4.0, "C": 2.8, "U": 2.8, "M": 2.4,
    "W": 2.4, "F": 2.2, "G": 2.0, "Y": 2.0, "P": 1.9, "B": 1.5, "V": 1.0,
    "K": 0.8, "J": 0.15, "X": 0.15, "Q": 0.10, "Z": 0.07,
}

DOMAIN_KEYWORDS: List[Tuple[str, Tuple[str, ...]]] = [
    ("ai", ("robot", "neural", "algorithm", "automation", "cyborg", "android", "ai ")),
    ("python", ("code", "coding", "computer", "software", "byte", "binary", "database", "web", "server", "program", "cpu", "tech", "internet", "online")),
    ("cyber", ("cipher", "encrypt", "secret", "spy", "password", "hack", "crypto", "virus", "security", "network")),
    ("space", ("planet", "star", "galaxy", "orbit", "moon", "lunar", "solar", "comet", "nasa", "mars", "jupiter", "venus", "saturn", "space", "astro", "cosmos", "sky")),
    ("physics", ("force", "energy", "gravity", "light", "laser", "optic", "wave", "sound", "heat", "magnet", "electric", "volt", "watt", "joule", "quantum", "photon", "atom", "nuclear")),
    ("chemistry", ("chemical", "element", "acid", "alkali", "metal", "alloy", "gas", "oxygen", "carbon", "iron", "gold", "silver", "zinc", "salt", "crystal", "oxide", "bond", "molecule")),
    ("biology", ("plant", "animal", "bird", "fish", "tree", "flower", "forest", "insect", "mammal", "reptile", "species", "gene", "dna", "cell", "seed", "leaf", "root", "genus", "flora", "fauna")),
    ("medical", ("doctor", "organ", "bone", "blood", "heart", "brain", "lung", "liver", "muscle", "tooth", "teeth", "skin", "disease", "medical", "drug", "pill", "surgery", "health", "pain", "body", "eye", "ear")),
    ("math", ("math", "number", "angle", "circle", "triangle", "square", "prime", "digit", "fraction", "sum", "ratio", "graph", "line", "plane", "curve", "zero", "cube", "geometry", "algebra")),
    ("engineering", ("engine", "machine", "bridge", "tool", "gear", "wheel", "steel", "motor", "train", "ship", "plane", "car", "auto", "build", "dam", "circuit", "battery", "tower", "pipe")),
    ("finance", ("bank", "money", "coin", "cash", "stock", "bond", "market", "tax", "trade", "dollar", "euro", "cent", "loan", "debt", "price", "cost", "profit", "fund", "pay", "buy", "sell", "wealth", "firm", "corp")),
    ("law", ("law", "legal", "court", "judge", "jury", "trial", "crime", "treaty", "senate", "congress", "vote", "right", "rule", "police", "prison", "lawyer", "politic", "gov", "bill", "act", "mayor", "guard")),
    ("history", ("ancient", "roman", "greek", "egypt", "king", "queen", "emperor", "empire", "war", "battle", "century", "dynasty", "medieval", "historic", "knight", "royal", "crown", "pharaoh", "castle")),
    ("geo", ("city", "capital", "country", "river", "mountain", "lake", "island", "ocean", "sea", "desert", "state", "nation", "border", "map", "europe", "asia", "africa", "america", "coast", "north", "south", "east", "west", "port", "town")),
    ("psych", ("mind", "mood", "emotion", "fear", "dream", "sleep", "memory", "think", "thought", "brain", "habit", "moral", "ethic", "mental", "feel", "love", "anger", "joy", "grief", "hope", "freud")),
    ("literature", ("novel", "book", "author", "poet", "poem", "poetry", "story", "fiction", "myth", "drama", "play", "writer", "word", "term", "verb", "noun", "latin", "french", "spanish", "greek", "slang", "idiom", "verse", "prose", "tale", "bible", "shakespeare")),
    ("arts", ("art", "paint", "artist", "sculpt", "statue", "museum", "design", "photo", "camera", "film", "movie", "actor", "actress", "cinema", "show", "tv", "comic", "fashion", "color", "hue", "shade", "craft", "draw")),
    ("music", ("music", "song", "sing", "singer", "band", "piano", "guitar", "violin", "drum", "horn", "jazz", "rock", "pop", "opera", "note", "chord", "tone", "tune", "choir", "album", "rap", "bass", "flute", "harp", "aria")),
    ("sports", ("sport", "game", "team", "ball", "player", "coach", "goal", "score", "match", "race", "olympic", "chess", "card", "golf", "tennis", "soccer", "hockey", "boxing", "baseball", "football", "win", "champ", "track", "field", "pitch")),
    ("food", ("food", "dish", "eat", "drink", "fruit", "veg", "meat", "cheese", "bread", "cake", "pie", "soup", "sauce", "spice", "herb", "sweet", "coffee", "tea", "wine", "beer", "cook", "meal", "salad", "pasta", "pizza", "rice", "sugar", "salt", "honey", "butter", "cream", "berry", "apple", "pear", "bean")),
]

WORD_RE = re.compile(r"^[A-Z]{4,8}$")
TOK_RE = re.compile(r"[a-z0-9]+")


class FixedBloomFilter:
    """Fixed 64 MB Bloom Filter (536M bits) — O(1) memory for 10M+ dedup."""

    def __init__(self, size_bytes: int = 64 * 1024 * 1024):
        self.num_bits = size_bytes * 8
        self.mask = self.num_bits - 1  # power of 2
        self.bits = bytearray(size_bytes)

    def _hashes(self, key: bytes) -> Tuple[int, int, int]:
        d = hashlib.blake2b(key, digest_size=12).digest()
        h1 = int.from_bytes(d[0:4], "little")
        h2 = int.from_bytes(d[4:8], "little")
        h3 = int.from_bytes(d[8:12], "little")
        return (h1 & self.mask, (h1 + h2) & self.mask, (h2 + h3) & self.mask)

    def add_if_new(self, key: str) -> bool:
        b = key.encode("utf-8", "ignore")
        p1, p2, p3 = self._hashes(b)
        m1, m2, m3 = 1 << (p1 & 7), 1 << (p2 & 7), 1 << (p3 & 7)
        i1, i2, i3 = p1 >> 3, p2 >> 3, p3 >> 3
        if (self.bits[i1] & m1) and (self.bits[i2] & m2) and (self.bits[i3] & m3):
            return False
        self.bits[i1] |= m1
        self.bits[i2] |= m2
        self.bits[i3] |= m3
        return True


def classify_fast(clue_lower: str) -> str:
    for dom, kws in DOMAIN_KEYWORDS:
        for kw in kws:
            if kw in clue_lower:
                return dom
    return "literature"


def compute_row(word: str, clue: str, dom: str, base_diff: int = 0) -> dict:
    n = len(word)
    unique_ratio = len(set(word)) / n
    vowels = sum(1 for c in word if c in "AEIOU") / n
    avg_freq = sum(LETTER_FREQ.get(c, 0.5) for c in word) / n
    rarity = max(0.0, 1.0 - (avg_freq / 9.0))
    clue_words = TOK_RE.findall(clue.lower())
    clue_len_norm = min(1.0, len(clue_words) / 24.0)
    if base_diff <= 0:
        base_diff = 3 if (n >= 7 and rarity >= 0.45) else (2 if (n >= 6 or rarity >= 0.35) else 1)
    est_guesses = max(1.2, min(5.8, 1.65 + 0.72 * (base_diff - 1) + 0.24 * (n - 4) + 0.85 * rarity + 0.35 * (1.0 - unique_ratio) - 0.22 * clue_len_norm))
    return {
        "w": word,
        "l": n,
        "d": DOM_TO_ID.get(dom, 15),
        "q": clue,
        "f": [
            round((n - 4.0) / 4.0, 3),
            round(unique_ratio, 3),
            round(vowels, 3),
            round(rarity, 3),
            round(clue_len_norm, 3),
        ],
        "y": round(est_guesses, 3),
    }


def iter_all_sources() -> Iterator[Tuple[str, str, str, int]]:
    # 1. Existing massive_all.jsonl (70,072 Jeopardy! + curated + encyclopedia)
    mp = DATA_DIR / "massive_all.jsonl"
    if mp.exists():
        with mp.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    yield str(r.get("word", "")), str(r.get("q", "")), str(r.get("domain", "")), int(r.get("difficulty", 1))
                except Exception:
                    continue

    # 2. albertxu/CrosswordQA (train.csv + valid.csv) -> id,clue,answer
    for fname in ("cqa_train.csv", "cqa_valid.csv"):
        cp = RAW_DIR / fname
        if not cp.exists():
            continue
        with cp.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)  # header
            for row in reader:
                if len(row) >= 3:
                    yield row[2], row[1], "", 0

    # 3. jeggers/more_crosswords (clues.csv) -> pubid,year,answer,clue,length,hint,hint2,hint3
    mcp = RAW_DIR / "mcw_clues.csv"
    if mcp.exists():
        with mcp.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)  # header
            while True:
                try:
                    row = next(reader)
                except StopIteration:
                    break
                except csv.Error:
                    continue
                if len(row) >= 4:
                    yield row[2], row[3], "", 0

    # 4. jeggers/crosswords (jeggers_cw.csv) -> rowid,clue,answer,definition,...
    jcp = RAW_DIR / "jeggers_cw.csv"
    if jcp.exists():
        with jcp.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)
            while True:
                try:
                    row = next(reader)
                except StopIteration:
                    break
                except csv.Error:
                    continue
                if len(row) >= 3:
                    clue_txt = re.sub(r"\s*\(\d+(?:,\d+)*\)\s*$", "", row[1]).strip()
                    yield row[2], clue_txt, "", 0

    # 5. NavidTerraNova/NYT-Crossword (nyt_cw.csv) -> Word,Clue
    ncp = RAW_DIR / "nyt_cw.csv"
    if ncp.exists():
        with ncp.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)
            while True:
                try:
                    row = next(reader)
                except StopIteration:
                    break
                except csv.Error:
                    continue
                if len(row) >= 2:
                    yield row[0], row[1], "", 0

    # 6. Open English WordNet 2023 (wordnet23.jsonl)
    wnp = RAW_DIR / "wordnet23.jsonl"
    if wnp.exists():
        with wnp.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                defn = str(r.get("Definition", "")).strip()
                if len(defn) < 12 or len(defn) > 190:
                    continue
                members = str(r.get("@members", "")).split()
                lex = str(r.get("@lexfile", "")).lower()
                dom_hint = ""
                if "animal" in lex or "plant" in lex:
                    dom_hint = "biology"
                elif "food" in lex:
                    dom_hint = "food"
                elif "body" in lex:
                    dom_hint = "medical"
                elif "feeling" in lex or "cognition" in lex:
                    dom_hint = "psych"
                for m in members:
                    parts = m.split("-")
                    if len(parts) >= 3 and parts[0] == "oewn":
                        w = parts[1]
                        if 4 <= len(w) <= 8 and w.isalpha():
                            yield w, f"Which {len(w)}-letter word means: {defn}?", dom_hint, 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream 10M+ clues into compact leak-free shards (<140 MB RAM)")
    parser.add_argument("--max-clues", type=int, default=10_000_000)
    parser.add_argument("--shard-size", type=int, default=250_000)
    parser.add_argument("--vocab-sample", type=int, default=250_000)
    parser.add_argument("--max-vocab", type=int, default=24576)
    args = parser.parse_args()

    t0 = time.time()
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any old shards
    for old in SHARD_DIR.glob("train_*.jsonl"):
        old.unlink()

    bloom = FixedBloomFilter(64 * 1024 * 1024)  # fixed 64 MB RAM!
    val_fh = (SHARD_DIR / "val.jsonl").open("w", encoding="utf-8")
    test_fh = (SHARD_DIR / "test.jsonl").open("w", encoding="utf-8")

    shard_idx = 0
    in_shard = 0
    train_fh = (SHARD_DIR / f"train_{shard_idx:04d}.jsonl").open("w", encoding="utf-8")
    train_shards = [f"train_{shard_idx:04d}.jsonl"]

    vocab_counter: Counter = Counter()
    by_len: Counter = Counter()
    by_dom: Counter = Counter()
    total = 0
    train_n = 0
    val_n = 0
    test_n = 0
    scanned = 0
    word_buckets: Dict[str, int] = {}

    try:
        for raw_w, raw_q, raw_dom, raw_diff in iter_all_sources():
            scanned += 1
            word = raw_w.upper().strip()
            if not WORD_RE.match(word):
                continue
            clue = raw_q.strip()
            if len(clue) < 5 or len(clue) > 220:
                continue
            clue_low = clue.lower()
            if not bloom.add_if_new(word + "|" + clue_low[:48]):
                continue
            # Mask direct answer leak if present
            if word.lower() in clue_low:
                clue = re.sub(re.escape(word), "_" * len(word), clue, flags=re.IGNORECASE)
                clue_low = clue.lower()

            dom = raw_dom if raw_dom in DOM_TO_ID else classify_fast(clue_low)
            rec = compute_row(word, clue, dom, raw_diff)
            line = json.dumps(rec, separators=(",", ":")) + "\n"

            # Deterministic leak-free word split (no 10M word set needed!)
            b = int.from_bytes(hashlib.blake2b(word.encode("ascii"), digest_size=2).digest(), "little") % 20
            if b == 18:
                if val_n < 100_000:
                    val_fh.write(line)
                    val_n += 1
            elif b == 19:
                if test_n < 100_000:
                    test_fh.write(line)
                    test_n += 1
            else:
                if in_shard >= args.shard_size:
                    train_fh.close()
                    shard_idx += 1
                    sname = f"train_{shard_idx:04d}.jsonl"
                    train_fh = (SHARD_DIR / sname).open("w", encoding="utf-8")
                    train_shards.append(sname)
                    in_shard = 0
                train_fh.write(line)
                in_shard += 1
                train_n += 1
                if total < args.vocab_sample:
                    vocab_counter.update(TOK_RE.findall(clue_low))

            total += 1
            by_len[len(word)] += 1
            by_dom[dom] += 1

            if total % 500_000 == 0:
                print(f"[10m] scanned={scanned:,} | kept={total:,} (train={train_n:,}, shards={len(train_shards)}) | {time.time()-t0:.1f}s", flush=True)
            if total >= args.max_clues:
                break
    finally:
        train_fh.close()
        val_fh.close()
        test_fh.close()

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for tok, _ in vocab_counter.most_common(args.max_vocab - 2):
        vocab[tok] = len(vocab)
    char_vocab = {chr(c): i + 1 for i, c in enumerate(range(ord("A"), ord("Z") + 1))}
    char_vocab["<PAD>"] = 0

    (SHARD_DIR / "vocab.json").write_text(
        json.dumps({"words": vocab, "chars": char_vocab, "domains": ALL_DOMAINS}, separators=(",", ":")),
        encoding="utf-8",
    )
    manifest = {
        "scannedRows": scanned,
        "totalUniqueClues": total,
        "trainRows": train_n,
        "valRows": val_n,
        "testRows": test_n,
        "trainShards": train_shards,
        "byLength": dict(sorted(by_len.items())),
        "byDomain": dict(by_dom.most_common()),
        "vocabSize": len(vocab),
        "elapsedSec": round(time.time() - t0, 1),
    }
    (SHARD_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== 10M SHARD BUILD COMPLETE ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
