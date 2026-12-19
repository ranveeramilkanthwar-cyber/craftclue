#!/usr/bin/env python3
"""
Tokenle World — PyTorch GPU Multi-Task Training Pipeline
--------------------------------------------------------
Trains `TokenleNet`, a dual-head neural model on your GPU (CUDA / AMP bf16-fp16
/ Apple MPS / CPU fallback):
  - Character BiGRU encoder over the 4–8 letter word spelling
  - Clue Text Embedding + Masked Mean-Pooling encoder
  - Domain & Structural Feature MLP (length, rarity, vowel/unique ratio)
  - Head 1: Expected Guesses / Difficulty Regressor (SmoothL1Loss)
  - Head 2: 20-Field Semantic Domain Classifier (CrossEntropyLoss)

When your real play logs exist in `tokenle_py_state.json`, they are
automatically folded in with higher sample weight for continuous fine-tuning!

Usage:
    python gpu_pipeline/dataset_builder.py
    python gpu_pipeline/train_gpu.py --epochs 40 --batch-size 64 --lr 2e-3
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PIPE_DIR = Path(__file__).resolve().parent
DATA_DIR = PIPE_DIR / "data"
CKPT_DIR = PIPE_DIR / "checkpoints"
ROOT_DIR = PIPE_DIR.parent
PY_STATE_FILE = ROOT_DIR / "tokenle_py_state.json"


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def pick_device() -> Tuple[torch.device, str]:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda"), f"CUDA ({name}, {vram_gb:.1f} GB VRAM)"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "Apple Silicon MPS"
    return torch.device("cpu"), "CPU (no GPU detected)"


class TokenleDataset(Dataset):
    def __init__(self, rows: List[dict], vocab: dict, max_word_len: int = 8, max_clue_len: int = 32):
        self.rows = rows
        self.word_vocab = vocab["words"]
        self.char_vocab = vocab["chars"]
        self.max_word_len = max_word_len
        self.max_clue_len = max_clue_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        chars = [self.char_vocab.get(ch, 0) for ch in r["word"][:self.max_word_len]]
        chars += [0] * (self.max_word_len - len(chars))

        toks = [self.word_vocab.get(t, 1) for t in tokenize(r["q"])[:self.max_clue_len]]
        if not toks:
            toks = [1]
        mask = [1.0] * len(toks) + [0.0] * (self.max_clue_len - len(toks))
        toks += [0] * (self.max_clue_len - len(toks))

        f = r["features"]
        struct = [
            float(f["lenNorm"]),
            float(f["uniqueRatio"]),
            float(f["vowelRatio"]),
            float(f["rarity"]),
            float(f["clueLenNorm"]),
        ]
        return (
            torch.tensor(chars, dtype=torch.long),
            torch.tensor(toks, dtype=torch.long),
            torch.tensor(mask, dtype=torch.float32),
            torch.tensor(struct, dtype=torch.float32),
            torch.tensor(float(r.get("targetGuesses", 3.0)), dtype=torch.float32),
            torch.tensor(int(r["domainId"]), dtype=torch.long),
            torch.tensor(float(r.get("sampleWeight", 1.0)), dtype=torch.float32),
        )


class TokenleNet(nn.Module):
    def __init__(self, char_vocab_size: int, word_vocab_size: int, num_domains: int, d_model: int = 128, dropout: float = 0.2):
        super().__init__()
        self.char_emb = nn.Embedding(char_vocab_size, 32, padding_idx=0)
        self.char_gru = nn.GRU(32, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)

        self.word_emb = nn.Embedding(word_vocab_size, d_model, padding_idx=0)
        self.struct_mlp = nn.Sequential(
            nn.Linear(5, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )

        fused_dim = d_model + d_model + 64
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Head 1: expected guesses regressor (clamped softly during inference to 1..6)
        self.guess_head = nn.Linear(d_model, 1)
        # Head 2: auxiliary domain classifier
        self.domain_head = nn.Linear(d_model, num_domains)

    def forward(self, chars: torch.Tensor, toks: torch.Tensor, mask: torch.Tensor, struct: torch.Tensor):
        c_emb = self.char_emb(chars)
        c_out, _ = self.char_gru(c_emb)
        c_vec = c_out.mean(dim=1)

        w_emb = self.word_emb(toks)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        w_vec = (w_emb * mask.unsqueeze(-1)).sum(dim=1) / denom

        s_vec = self.struct_mlp(struct)
        h = self.fusion(torch.cat([c_vec, w_vec, s_vec], dim=-1))
        pred_guesses = self.guess_head(h).squeeze(-1)
        domain_logits = self.domain_head(h)
        return pred_guesses, domain_logits


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def augment_with_play_logs(train_rows: List[dict]) -> int:
    """Fold real player attempts from tokenle_py_state.json into training with 3x weight."""
    if not PY_STATE_FILE.exists():
        return 0
    try:
        state = json.loads(PY_STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0

    by_word = {r["word"]: r for r in train_rows}
    added = 0
    for rec in state.get("recent", []):
        w = str(rec.get("word", "")).upper()
        if w in by_word:
            clone = dict(by_word[w])
            attempts = float(rec.get("attempts", 4))
            clone["targetGuesses"] = attempts if rec.get("won") else 6.0
            clone["sampleWeight"] = 3.0
            train_rows.append(clone)
            added += 1
    return added


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype) -> dict:
    model.eval()
    mae_sum = 0.0
    dom_correct = 0
    total = 0
    reg_fn = nn.SmoothL1Loss(reduction="sum")
    loss_sum = 0.0
    with torch.no_grad():
        for chars, toks, mask, struct, y_g, y_d, _w in loader:
            chars, toks, mask, struct = chars.to(device), toks.to(device), mask.to(device), struct.to(device)
            y_g, y_d = y_g.to(device), y_d.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                pg, logits = model(chars, toks, mask, struct)
                loss = reg_fn(pg, y_g)
            loss_sum += float(loss.item())
            mae_sum += float((pg - y_g).abs().sum().item())
            dom_correct += int((logits.argmax(dim=-1) == y_d).sum().item())
            total += int(y_g.size(0))
    return {
        "loss": loss_sum / max(1, total),
        "mae": mae_sum / max(1, total),
        "domainAcc": dom_correct / max(1, total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TokenleNet on GPU with PyTorch AMP")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--aux-weight", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not (DATA_DIR / "vocab.json").exists():
        raise SystemExit("Run `python gpu_pipeline/dataset_builder.py` first to build training splits.")

    device, device_label = pick_device()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[train] Device: {device_label} | AMP dtype: {amp_dtype if device.type == 'cuda' else 'fp32'}")

    vocab = json.loads((DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    test_rows = load_jsonl(DATA_DIR / "test.jsonl")

    extra = augment_with_play_logs(train_rows)
    print(f"[train] Splits: train={len(train_rows)} (+{extra} real log rows), val={len(val_rows)}, test={len(test_rows)}")

    train_loader = DataLoader(TokenleDataset(train_rows, vocab), batch_size=args.batch_size, shuffle=True, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(TokenleDataset(val_rows, vocab), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(TokenleDataset(test_rows, vocab), batch_size=args.batch_size, shuffle=False)

    model = TokenleNet(
        char_vocab_size=len(vocab["chars"]) + 1,
        word_vocab_size=len(vocab["words"]) + 1,
        num_domains=len(vocab["domains"]),
        d_model=args.d_model,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    reg_fn = nn.SmoothL1Loss(reduction="none")
    cls_fn = nn.CrossEntropyLoss(reduction="none")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_mae = float("inf")
    best_metrics = {}
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for chars, toks, mask, struct, y_g, y_d, sw in train_loader:
            chars, toks, mask, struct = chars.to(device), toks.to(device), mask.to(device), struct.to(device)
            y_g, y_d, sw = y_g.to(device), y_d.to(device), sw.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                pg, logits = model(chars, toks, mask, struct)
                loss_reg = (reg_fn(pg, y_g) * sw).mean()
                loss_cls = (cls_fn(logits, y_d) * sw).mean()
                loss = loss_reg + args.aux_weight * loss_cls

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tr_loss += float(loss.item())

        val_m = evaluate(model, val_loader, device, amp_dtype)
        row = {
            "epoch": epoch,
            "trainLoss": round(tr_loss / max(1, len(train_loader)), 4),
            "valMAE": round(val_m["mae"], 4),
            "valDomainAcc": round(val_m["domainAcc"], 4),
        }
        history.append(row)

        if val_m["mae"] < best_mae:
            best_mae = val_m["mae"]
            best_metrics = row
            torch.save({
                "model_state": model.state_dict(),
                "config": {
                    "char_vocab_size": len(vocab["chars"]) + 1,
                    "word_vocab_size": len(vocab["words"]) + 1,
                    "num_domains": len(vocab["domains"]),
                    "d_model": args.d_model,
                },
                "vocab": vocab,
                "metrics": best_metrics,
            }, CKPT_DIR / "tokenle_best.pt")

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={row['trainLoss']:.4f} | val_MAE={row['valMAE']:.4f} | val_dom_acc={row['valDomainAcc']:.2%}")

    # Load best checkpoint & run test set evaluation
    ckpt = torch.load(CKPT_DIR / "tokenle_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    test_m = evaluate(model, test_loader, device, amp_dtype)
    elapsed = round(time.time() - t0, 2)

    report = {
        "device": device_label,
        "elapsedSec": elapsed,
        "bestVal": best_metrics,
        "test": {"mae": round(test_m["mae"], 4), "domainAcc": round(test_m["domainAcc"], 4)},
        "history": history,
    }
    (CKPT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[done] Trained in {elapsed}s | Test MAE={test_m['mae']:.4f} guesses | Test Domain Acc={test_m['domainAcc']:.2%}")
    print(f"[done] Saved checkpoint -> {CKPT_DIR / 'tokenle_best.pt'}")
    print("[done] Start `python server.py` to serve predictions live in Tokenle World!")


if __name__ == "__main__":
    main()
