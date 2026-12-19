#!/usr/bin/env python3
"""
Tokenle World — Scalable Hugging Face Wikipedia Streaming Downloader
---------------------------------------------------------------------
Streams the official English Wikipedia dataset (`wikimedia/wikipedia`,
config `20231101.en`) via Hugging Face `datasets` WITHOUT downloading
the entire multi-GB archive to disk!

Extracts thousands of clean 4–8 letter single-word encyclopedia concepts,
classifies them into all 20 world fields, strips pronunciations/spoilers,
and exports BOTH:
  - gpu_pipeline/data/wikipedia_clues.jsonl  (for GPU training)
  - js/dataset_wiki.js                       (capped browser bundle, default 2000)

Usage:
    pip install datasets
    python gpu_pipeline/download_wikipedia.py --max-clues 10000 --browser-cap 2000
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"

FIELD_KEYWORDS: Dict[str, List[str]] = {
    "ai": ["artificial intelligence", "neural network", "machine learning", "language model", "deep learning", "transformer", "backpropagation", "robotics", "inference", "embedding"],
    "python": ["programming", "software", "computer science", "algorithm", "compiler", "data structure", "python", "operating system", "database", "syntax", "coding", "variable"],
    "cyber": ["cryptography", "security", "encryption", "cipher", "network", "protocol", "firewall", "malware", "hacker", "internet", "authentication", "packet"],
    "physics": ["physics", "mechanics", "thermodynamics", "optics", "electromagnetic", "quantum", "photon", "velocity", "momentum", "gravity", "wavelength", "energy", "plasma"],
    "chemistry": ["chemical", "element", "molecule", "atom", "compound", "acid", "ion", "reaction", "periodic table", "metal", "polymer", "enzyme", "catalyst", "oxide"],
    "space": ["planet", "star", "galaxy", "astronomy", "orbit", "solar system", "comet", "asteroid", "nebula", "lunar", "spacecraft", "constellation", "cosmo"],
    "biology": ["species", "organism", "plant", "animal", "ecosystem", "cell", "evolution", "genus", "forest", "habitat", "botany", "zoology", "fungi", "flora"],
    "medical": ["anatomy", "organ", "medical", "disease", "blood", "muscle", "bone", "surgery", "vaccine", "immune", "symptom", "infection", "therapy", "hormone"],
    "math": ["mathematics", "geometry", "algebra", "calculus", "theorem", "number", "matrix", "polygon", "equation", "prime", "graph theory", "probability", "topology"],
    "engineering": ["engineering", "machine", "circuit", "turbine", "bridge", "mechanical", "electrical", "engine", "hydraulic", "valve", "gear", "aircraft", "semiconductor"],
    "finance": ["economics", "finance", "currency", "market", "stock", "bank", "tax", "trade", "investment", "credit", "capital", "inflation", "accounting"],
    "law": ["law", "court", "legal", "constitution", "treaty", "parliament", "statute", "judge", "verdict", "government", "rights", "crime", "senate"],
    "history": ["century", "empire", "ancient", "dynasty", "medieval", "kingdom", "war", "emperor", "pharaoh", "historical", "revolution", "monarch", "dynasty"],
    "geo": ["country", "city", "river", "mountain", "island", "desert", "ocean", "continent", "capital of", "lake", "valley", "climate", "peninsula", "region"],
    "psych": ["psychology", "emotion", "cognitive", "mental", "behavior", "philosophy", "ethics", "perception", "memory", "consciousness", "personality", "therapy"],
    "literature": ["literature", "novel", "poetry", "poem", "author", "genre", "drama", "mythology", "fiction", "narrative", "rhetoric", "linguistics", "language"],
    "arts": ["painting", "sculpture", "architecture", "visual art", "design", "ceramic", "gallery", "drawing", "canvas", "museum", "pottery"],
    "music": ["music", "instrument", "orchestra", "symphony", "genre", "melody", "chord", "rhythm", "opera", "song", "guitar", "piano", "violin"],
    "sports": ["sport", "game", "olympic", "athletic", "championship", "player", "team", "ball", "match", "racing", "chess", "tournament"],
    "food": ["food", "dish", "fruit", "vegetable", "spice", "bread", "cheese", "beverage", "soup", "cuisine", "cooking", "dessert", "grain", "tea", "coffee"],
}

DOMAIN_SHORT = {
    "ai": "AI", "python": "coding", "cyber": "security", "physics": "physics",
    "chemistry": "chemistry", "space": "space", "biology": "biology", "medical": "medical",
    "math": "math", "engineering": "engineering", "finance": "economics", "law": "law",
    "history": "history", "geo": "geography", "psych": "psychology", "literature": "literature",
    "arts": "art", "music": "music", "sports": "sports", "food": "culinary",
}

BANNED = {
    "LIST", "DATA", "STUB", "HELP", "USER", "FILE", "TALK", "NONE", "TYPE",
    "NAME", "TIME", "YEAR", "DAYS", "WEEK", "WORD", "WORK", "LIFE", "VIEW",
    "PAGE", "PART", "MAIN", "HOME", "FORM", "FREE", "HIGH", "FULL", "GOOD",
    "BEST", "MALE", "BLUE", "TRUE", "FAKE", "NEWS", "WIKI", "ZERO", "FIVE",
}


def load_existing_words() -> set:
    seen = set()
    for name in ("dataset_a.js", "dataset_b.js", "dataset_world_46.js", "dataset_world_78.js"):
        p = ROOT / "js" / name
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        try:
            arr = json.loads(text[text.index("["):text.rindex("]") + 1])
            for item in arr:
                w = str(item.get("word", "")).upper().strip()
                if w:
                    seen.add(w)
        except (ValueError, json.JSONDecodeError):
            pass
    return seen


def classify_field(title: str, intro: str) -> Optional[str]:
    hay = (title + " " + intro).lower()
    best_dom = None
    best_score = 0
    for dom, kws in FIELD_KEYWORDS.items():
        score = sum(1 for kw in kws if kw in hay)
        if score > best_score:
            best_score = score
            best_dom = dom
    return best_dom if best_score >= 2 else None


def build_clue(title: str, text: str) -> Optional[dict]:
    if not re.fullmatch(r"[A-Za-z]{4,8}", title):
        return None
    if title.isupper() and len(title) <= 5:
        return None
    flat = re.sub(r"\([^()]{0,160}\)", "", text[:650].replace("\n", " "))
    flat = re.sub(r"\s+", " ", flat).strip()
    m = re.match(r"^(.{35,220}?[.!?])(?:\s|$)", flat)
    if not m:
        return None
    sent = m.group(1)
    if re.search(r"may refer to|can refer to|is a list of|disambiguation|given name|surname|film directed", sent, re.I):
        return None
    dom = classify_field(title, sent)
    if not dom:
        return None

    esc = re.escape(title)
    lead = re.match(rf"^(?:in\s+[a-z\s,]+,\s+)?(?:(?:a|an|the)\s+)?{esc}(?:s|es|ed|ing)?\s+(is|was|are|were|refers to|denotes|represents|describes)\s+", sent, re.I)
    if not lead:
        return None
    verb = lead.group(1).lower()
    body = sent[lead.end():].rstrip(".!?").strip()
    body = re.sub(esc, "_____", body, flags=re.I)
    if len(title) >= 5:
        body = re.sub(rf"\b{re.escape(title[:-1])}[a-z]{{0,4}}\b", "_____", body, flags=re.I)
    if len(body) < 24 or len(body) > 180 or body.count("_____") > 2:
        return None

    upper = title.upper()
    vowels = sum(1 for c in upper if c in "AEIOU")
    rare = sum(1 for c in upper if c in "JQXZVKW")
    diff = 3 if (len(upper) >= 7 and rare >= 1) else 2 if (len(upper) >= 7 or rare >= 1) else 1
    q = f"Which {len(upper)}-letter {DOMAIN_SHORT[dom]} term {verb} {body}?"
    return {
        "word": upper,
        "domain": dom,
        "tags": [dom],
        "difficulty": diff,
        "q": q,
        "def": (body[0].lower() + body[1:] + ".") if body else "",
        "hint": f"Wikipedia ({dom}): {len(upper)} letters, {vowels} vowel{'s' if vowels != 1 else ''}, ends with '{upper[-1]}'.",
        "source": "wikipedia",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream English Wikipedia from Hugging Face for Tokenle World")
    parser.add_argument("--config", default="20231101.en", help="wikimedia/wikipedia config (default: 20231101.en)")
    parser.add_argument("--max-clues", type=int, default=6000, help="Total Wikipedia clues to save in JSONL")
    parser.add_argument("--max-per-domain", type=int, default=450, help="Cap per field to keep all 20 balanced")
    parser.add_argument("--browser-cap", type=int, default=1600, help="Max clues bundled into js/dataset_wiki.js")
    parser.add_argument("--max-scan", type=int, default=250000, help="Max articles to scan before stopping")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Install Hugging Face datasets first: pip install datasets")

    existing = load_existing_words()
    print(f"[wiki] Streaming wikimedia/wikipedia ({args.config}) — skipping {len(existing)} existing words...")

    ds = load_dataset("wikimedia/wikipedia", args.config, split="train", streaming=True)
    ds = ds.select_columns(["title", "text"])

    collected: List[dict] = []
    by_dom: Counter = Counter()
    scanned = 0

    for row in ds:
        scanned += 1
        title = str(row.get("title", "")).strip()
        upper = title.upper()
        if upper not in existing and upper not in BANNED:
            clue = build_clue(title, str(row.get("text", "")))
            if clue and by_dom[clue["domain"]] < args.max_per_domain:
                existing.add(upper)
                collected.append(clue)
                by_dom[clue["domain"]] += 1
                if len(collected) % 500 == 0:
                    print(f"[wiki] Scanned {scanned:,} articles -> collected {len(collected):,} clues...")
        if len(collected) >= args.max_clues or scanned >= args.max_scan:
            break

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = DATA_DIR / "wikipedia_clues.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for c in collected:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    browser_subset = collected[: args.browser_cap]
    js_path = ROOT / "js" / "dataset_wiki.js"
    header = (
        f"/* Tokenle World — Hugging Face Wikipedia Dataset ({len(browser_subset)} browser clues; "
        f"{len(collected)} total in gpu_pipeline/data/wikipedia_clues.jsonl) */\n"
    )
    js_path.write_text(header + "window.TOKENLE_DATASET_WIKI = " + json.dumps(browser_subset, indent=2) + ";\n", encoding="utf-8")

    print(f"\n[wiki] DONE! Scanned {scanned:,} -> Saved {len(collected):,} clues.")
    print("[wiki] Per field:", dict(by_dom.most_common()))
    print(f"[wiki] GPU JSONL: {jsonl_path}")
    print(f"[wiki] Browser JS ({len(browser_subset)} clues): {js_path}")


if __name__ == "__main__":
    main()
