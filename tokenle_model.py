#!/usr/bin/env python3
"""
Craftclue — Adaptive Python Model, Optional GPU Checkpoint Inference & CLI
-------------------------------------------------------------------------------
Zero external dependencies required by default (pure Python 3 stdlib).
Automatically loads the encrypted vault (`data/clues_vault.ccv`) or dataset
packs across 20 real-world fields and word lengths 4–8!

If you train on your GPU using `gpu_pipeline/train_gpu.py`, this model
automatically loads `gpu_pipeline/checkpoints/tokenle_best.pt` via PyTorch
for live neural difficulty prediction (with clean fallback if PyTorch or the
checkpoint is not installed yet).
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = BASE_DIR / "tokenle_py_state.json"
GPU_CKPT = BASE_DIR / "gpu_pipeline" / "checkpoints" / "tokenle_best.pt"

DOMAIN_META: Dict[str, str] = {
    "all": "All Fields (World Mix)",
    "ai": "AI & Machine Learning",
    "python": "Python & Software",
    "cyber": "Cybersecurity & Net",
    "physics": "Physics & Optics",
    "chemistry": "Chemistry & Elements",
    "space": "Astronomy & Space",
    "biology": "Biology & Ecology",
    "medical": "Medicine & Anatomy",
    "math": "Math & Logic",
    "engineering": "Engineering & Robotics",
    "finance": "Finance & Economics",
    "law": "Law & Civics",
    "history": "World History",
    "geo": "Geography & Nations",
    "psych": "Psychology & Mind",
    "literature": "Literature & Language",
    "arts": "Visual Arts & Design",
    "music": "Music & Sound",
    "sports": "Sports & Games",
    "food": "Food & Everyday Life",
}

SPACE_WORDS = {"ORBIT", "SOLAR", "LUNAR", "STARS", "COMET", "EARTH", "VENUS", "PLUTO", "SPACE"}
CHEM_WORDS = {"ATOMS", "ARGON", "XENON", "BORON", "ACIDS", "BASES", "METAL", "STEEL", "OZONE"}


def _normalize_domain(raw_dom: str, word: str) -> str:
    if raw_dom in DOMAIN_META and raw_dom != "all":
        return raw_dom
    if raw_dom == "science":
        if word in SPACE_WORDS:
            return "space"
        if word in CHEM_WORDS:
            return "chemistry"
        return "physics"
    return "geo"


def _parse_js_dataset(path: Path) -> List[dict]:
    text = path.read_text(encoding="utf-8")
    start = text.index("[")
    end = text.rindex("]") + 1
    return json.loads(text[start:end])


def load_dataset() -> List[dict]:
    """Load, validate (4–8 letters), and deduplicate clue vault or JS datasets."""
    raw: List[dict] = []
    try:
        from vault import VAULT_PATH, open_vault
        if VAULT_PATH.exists():
            raw.extend(open_vault(VAULT_PATH))
    except Exception:
        pass
    if not raw:
        for fname in ("dataset_a.js", "dataset_b.js", "dataset_world_46.js", "dataset_world_78.js", "dataset_wiki.js"):
            p = BASE_DIR / "js" / fname
            if p.exists():
                raw.extend(_parse_js_dataset(p))

    seen = set()
    cleaned: List[dict] = []
    for item in raw:
        word = str(item.get("word", "")).upper().strip()
        if not re.fullmatch(r"[A-Z]{4,8}", word):
            continue
        q = str(item.get("q", "")).strip()
        if not q or q == "invalid":
            continue
        if word in seen:
            continue
        seen.add(word)
        dom = _normalize_domain(str(item.get("domain", "geo")), word)
        tags = {dom}
        for t in item.get("tags", []):
            if t in DOMAIN_META and t != "all":
                tags.add(t)
            elif t == "science":
                tags.update(("physics", "chemistry", "space", "biology"))
        entry = dict(item)
        entry["word"] = word
        entry["len"] = len(word)
        entry["domain"] = dom
        entry["tags"] = sorted(tags)
        cleaned.append(entry)
    return cleaned


def evaluate_guess(guess: str, target: str) -> List[str]:
    """Two-pass Wordle evaluator supporting any word length N (4–8)."""
    t = list(target.upper())
    g = list(guess.upper())
    n = len(t)
    result = ["absent"] * n

    for i in range(n):
        if i < len(g) and g[i] == t[i]:
            result[i] = "correct"
            t[i] = "#"
            g[i] = "*"

    for i in range(n):
        if i < len(g) and g[i] != "*":
            if g[i] in t:
                result[i] = "present"
                t[t.index(g[i])] = "#"

    return result


def pattern_key(evals: List[str]) -> str:
    return "".join("C" if s == "correct" else "P" if s == "present" else "A" for s in evals)


def analyze_entropy(guesses: List[str], target: str, pool: List[str]) -> dict:
    same_len_pool = [w for w in pool if len(w) == len(target)] or list(pool)
    candidates = list(same_len_pool)
    steps = []
    for idx, guess in enumerate(guesses, start=1):
        ev = evaluate_guess(guess, target)
        pat = pattern_key(ev)
        prev_n = len(candidates)
        remaining = [w for w in candidates if pattern_key(evaluate_guess(guess, w)) == pat]
        next_n = len(remaining)
        ratio = (prev_n / next_n) if next_n > 0 else max(prev_n, 1)
        bits = round(math.log2(ratio), 2) if prev_n > 0 else 0.0
        steps.append({
            "step": idx,
            "guess": guess,
            "evals": ev,
            "prevCount": prev_n,
            "nextCount": next_n,
            "bitsGained": max(0.0, bits),
        })
        candidates = remaining

    total_bits = round(sum(s["bitsGained"] for s in steps), 2)
    max_bits = round(math.log2(max(len(same_len_pool), 1)), 2)
    return {"poolSize": len(same_len_pool), "totalBits": total_bits, "maxBits": max_bits, "steps": steps}


def _try_load_gpu_model() -> Tuple[Optional[object], Optional[dict], Optional[object]]:
    """Optionally load trained PyTorch CraftclueNet or TokenleNet checkpoint if available."""
    if not GPU_CKPT.exists():
        return None, None, None
    try:
        import torch
        from gpu_pipeline.dataset_builder import compute_features, tokenize_text

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(GPU_CKPT, map_location=device, weights_only=True)
        if ckpt.get("arch") == "CraftclueTurboNet":
            from gpu_pipeline.train_gpu_turbo import CraftclueTurboNet
            model = CraftclueTurboNet(**ckpt["config"]).to(device)
            seq_len = 24
        elif ckpt.get("arch") == "CraftclueNet":
            from gpu_pipeline.train_10m_streaming import CraftclueNet
            model = CraftclueNet(**ckpt["config"]).to(device)
            seq_len = 24
        else:
            from gpu_pipeline.train_gpu import TokenleNet
            model = TokenleNet(**ckpt["config"]).to(device)
            seq_len = 32
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return model, {"vocab": ckpt["vocab"], "compute": compute_features, "tok": tokenize_text, "seq_len": seq_len}, device
    except Exception:
        return None, None, None


class AdaptiveTokenleModel:
    """Beta-Posterior + optional PyTorch GPU neural difficulty scorer."""

    def __init__(self, dataset: Optional[List[dict]] = None, state_path: Path = STATE_FILE):
        self.dataset = dataset if dataset is not None else load_dataset()
        self.word_map = {d["word"]: d for d in self.dataset}
        self.all_words = [d["word"] for d in self.dataset]
        self.state_path = state_path
        self.state = self._load_state()
        self.gpu_model, self.gpu_meta, self.gpu_device = _try_load_gpu_model()

    def _default_state(self) -> dict:
        return {
            "played": 0,
            "won": 0,
            "streak": 0,
            "maxStreak": 0,
            "dist": [0, 0, 0, 0, 0, 0],
            "unlocked": [],
            "domainAlpha": {k: 1.0 for k in DOMAIN_META if k != "all"},
            "domainBeta": {k: 1.0 for k in DOMAIN_META if k != "all"},
            "domainAttempts": {k: 0 for k in DOMAIN_META if k != "all"},
            "recent": [],
        }

    def _load_state(self) -> dict:
        if self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                base = self._default_state()
                for k, v in loaded.items():
                    if isinstance(base.get(k), dict) and isinstance(v, dict):
                        base[k].update(v)
                    else:
                        base[k] = v
                return base
            except (json.JSONDecodeError, OSError):
                pass
        return self._default_state()

    def save(self) -> None:
        try:
            self.state_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        except OSError:
            pass

    def domain_mastery(self, domain: str) -> float:
        a = float(self.state["domainAlpha"].get(domain, 1.0))
        b = float(self.state["domainBeta"].get(domain, 1.0))
        return a / (a + b)

    def predict_expected_guesses(self, entry: dict) -> float:
        """Predict expected guesses (1..6) using GPU TokenleNet if loaded, else heuristic."""
        if self.gpu_model is not None and self.gpu_meta is not None:
            try:
                import torch
                vocab = self.gpu_meta["vocab"]
                feats = self.gpu_meta["compute"](entry["word"], entry["q"], int(entry.get("difficulty", 1)))
                chars = [vocab["chars"].get(ch, 0) for ch in entry["word"][:8]]
                chars += [0] * (8 - len(chars))
                seq_len = int(self.gpu_meta.get("seq_len", 32))
                toks = [vocab["words"].get(t, 1) for t in self.gpu_meta["tok"](entry["q"])[:seq_len]] or [1]
                mask = [1.0] * len(toks) + [0.0] * (seq_len - len(toks))
                toks += [0] * (seq_len - len(toks))
                struct = [feats["lenNorm"], feats["uniqueRatio"], feats["vowelRatio"], feats["rarity"], feats["clueLenNorm"]]
                with torch.no_grad():
                    pg, _ = self.gpu_model(
                        torch.tensor([chars], dtype=torch.long, device=self.gpu_device),
                        torch.tensor([toks], dtype=torch.long, device=self.gpu_device),
                        torch.tensor([mask], dtype=torch.float32, device=self.gpu_device),
                        torch.tensor([struct], dtype=torch.float32, device=self.gpu_device),
                    )
                return max(1.0, min(6.0, float(pg.item())))
            except Exception:
                pass
        return 1.8 + 0.85 * (int(entry.get("difficulty", 1)) - 1) + 0.25 * (len(entry["word"]) - 4)

    def pick_next_word(
        self,
        domain: str = "all",
        length_opt: str = "random",
        mode: str = "smart",
        exclude: Optional[List[str]] = None,
    ) -> dict:
        excluded = set(w.upper() for w in (exclude or []))
        unlocked = set(self.state.get("unlocked", []))

        if domain == "all" or domain not in DOMAIN_META:
            pool = list(self.dataset)
        else:
            pool = [d for d in self.dataset if domain in d.get("tags", [d["domain"]])] or list(self.dataset)

        if length_opt != "random":
            try:
                t_len = int(length_opt)
                by_len = [d for d in pool if d["len"] == t_len]
                if by_len:
                    pool = by_len
            except ValueError:
                pass

        candidates = [d for d in pool if d["word"] not in excluded and d["word"] not in unlocked]
        if not candidates:
            candidates = [d for d in pool if d["word"] not in excluded] or pool

        if mode != "smart":
            chosen = random.choice(candidates)
            return {
                "entry": chosen,
                "reason": f"Random pick from {DOMAIN_META.get(domain, 'All Fields')} ({len(pool)} clues).",
                "mastery": round(self.domain_mastery(chosen["domain"]) * 100),
            }

        scored = []
        total_plays = max(1, sum(self.state["domainAttempts"].values()))
        for item in candidates:
            dom = item["domain"]
            mastery = self.domain_mastery(dom)
            plays = self.state["domainAttempts"].get(dom, 0)
            target_guesses = 2.0 + 2.5 * mastery
            est_guesses = self.predict_expected_guesses(item)
            weakness_bonus = (1.0 - mastery) * 1.4 if domain == "all" else 0.0
            explore_bonus = 0.55 * math.sqrt(math.log(total_plays + 2) / (plays + 1))
            calib_score = 1.0 - 0.30 * abs(est_guesses - target_guesses)
            jitter = random.uniform(0.0, 0.42)
            scored.append((weakness_bonus + explore_bonus + calib_score + jitter, item, mastery, est_guesses))

        scored.sort(key=lambda x: x[0], reverse=True)
        _, chosen, mastery, est_g = scored[0]
        src = "GPU TokenleNet" if self.gpu_model is not None else "Beta-Posterior Coach"
        reason = f"{src} picked {DOMAIN_META.get(chosen['domain'], chosen['domain'])} ({chosen['len']}L, est. {est_g:.1f} guesses, mastery {round(mastery*100)}%)."
        return {"entry": chosen, "reason": reason, "mastery": round(mastery * 100)}

    def record_result(self, word: str, won: bool, attempts: int, hints_used: int = 0) -> dict:
        w = word.upper()
        item = self.word_map.get(w)
        self.state["played"] += 1
        if won:
            self.state["won"] += 1
            self.state["streak"] += 1
            self.state["maxStreak"] = max(self.state["maxStreak"], self.state["streak"])
            if 1 <= attempts <= 6:
                self.state["dist"][attempts - 1] += 1
        else:
            self.state["streak"] = 0

        if w not in self.state["unlocked"]:
            self.state["unlocked"].append(w)

        if item:
            dom = item["domain"]
            self.state["domainAttempts"][dom] = self.state["domainAttempts"].get(dom, 0) + 1
            weight = max(0.35, 1.0 - 0.15 * hints_used - 0.06 * max(0, attempts - 3))
            if won:
                self.state["domainAlpha"][dom] = self.state["domainAlpha"].get(dom, 1.0) + weight
            else:
                self.state["domainBeta"][dom] = self.state["domainBeta"].get(dom, 1.0) + 1.0

        self.state["recent"].insert(0, {"word": w, "won": won, "attempts": attempts})
        self.state["recent"] = self.state["recent"][:100]
        self.save()
        return self.summary()

    def summary(self) -> dict:
        domains = {}
        for dom_id, label in DOMAIN_META.items():
            if dom_id == "all":
                continue
            words_in_dom = [d for d in self.dataset if dom_id in d.get("tags", [d["domain"]])]
            unlocked = sum(1 for d in words_in_dom if d["word"] in self.state["unlocked"])
            domains[dom_id] = {
                "label": label,
                "total": len(words_in_dom),
                "unlocked": unlocked,
                "attempts": self.state["domainAttempts"].get(dom_id, 0),
                "masteryPct": round(self.domain_mastery(dom_id) * 100),
            }
        return {
            "datasetSize": len(self.dataset),
            "gpuCheckpointLoaded": self.gpu_model is not None,
            "played": self.state["played"],
            "won": self.state["won"],
            "streak": self.state["streak"],
            "maxStreak": self.state["maxStreak"],
            "dist": self.state["dist"],
            "unlockedCount": len(self.state["unlocked"]),
            "domains": domains,
        }


def _color_tile(letter: str, status: str) -> str:
    if status == "correct":
        return f"\033[42;97m {letter} \033[0m"
    if status == "present":
        return f"\033[43;30m {letter} \033[0m"
    return f"\033[100;37m {letter} \033[0m"


def run_cli() -> None:
    model = AdaptiveTokenleModel()
    gpu_tag = "GPU TokenleNet Loaded" if model.gpu_model is not None else "Beta-Posterior Mode"
    print(f"\n=== Craftclue CLI ({gpu_tag}) ===")
    print(f"Loaded {len(model.dataset)} unique clues (4–8 letters) across {len(DOMAIN_META) - 1} world fields.\n")

    len_raw = input("Word length (4, 5, 6, 7, 8, or random) [random]: ").strip().lower()
    length_opt = len_raw if len_raw in ("4", "5", "6", "7", "8", "random") else "random"

    keys = list(DOMAIN_META.keys())
    for i, k in enumerate(keys):
        print(f"  [{i:2d}] {DOMAIN_META[k]}")
    raw_choice = input("\nChoose field number (default 0 = All Fields Random): ").strip()
    try:
        dom = keys[int(raw_choice)] if raw_choice else "all"
    except (ValueError, IndexError):
        dom = "all"

    while True:
        pick = model.pick_next_word(domain=dom, length_opt=length_opt, mode="smart")
        entry = pick["entry"]
        target = entry["word"]
        print(f"\n--- {DOMAIN_META.get(entry['domain'], entry['domain'])} · {len(target)} Letters (Diff {entry.get('difficulty', 1)}/3) ---")
        print(f"Coach: {pick['reason']}")
        print(f"Clue: {entry['q']}")
        if entry.get("code"):
            print(f"Code: {entry['code']}")
        print("Type your guess, 'hint' for help, or 'quit' to exit.\n")

        guesses: List[str] = []
        hints = 0
        won = False
        while len(guesses) < 6:
            g = input(f"Guess {len(guesses) + 1}/6 ({len(target)} letters) > ").strip().upper()
            if g in ("QUIT", "EXIT"):
                print(f"Word was: {target} — {entry['def']}")
                return
            if g == "HINT":
                hints += 1
                print(f"  Hint: {entry.get('hint', '')}" if hints == 1 else f"  Hint: Starts with '{target[0]}'")
                continue
            if not re.fullmatch(rf"[A-Z]{{{len(target)}}}", g):
                print(f"  Enter exactly {len(target)} letters A-Z.")
                continue
            guesses.append(g)
            ev = evaluate_guess(g, target)
            print("  " + " ".join(_color_tile(g[i], ev[i]) for i in range(len(target))))
            if g == target:
                won = True
                break

        stats = model.record_result(target, won, len(guesses), hints)
        ent = analyze_entropy(guesses, target, model.all_words)
        print(f"\n{'INFERENCE SUCCESSFUL!' if won else 'Out of tries!'} {target} — {entry['def']}")
        print(f"Entropy: {ent['totalBits']}/{ent['maxBits']} bits | Streak: {stats['streak']} | Win%: {round((stats['won']/max(1,stats['played']))*100)}%")
        if input("\nPlay next word? (Y/n): ").strip().lower() == "n":
            break


if __name__ == "__main__":
    run_cli()
