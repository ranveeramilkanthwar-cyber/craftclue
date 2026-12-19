#!/usr/bin/env python3
"""
Craftclue — High-Utilization GPU-Resident Pure-TF32 Trainer
-------------------------------------------------------------
Replaces non-cuDNN Conv1d layers with 100% pure cuBLAS TF32 linear/attention
matrix multiplications for maximum throughput on NVIDIA RTX 5050 (`sm_120`),
loads pre-packed binary `.pt` shards directly into VRAM (zero CPU tokenization
bottleneck), and renders a real-time progress bar with elapsed time & ETA.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn

PIPE_DIR = Path(__file__).resolve().parent
PT_DIR = PIPE_DIR / "data" / "shards_pt"
CKPT_DIR = PIPE_DIR / "checkpoints"
PROGRESS_FILE = CKPT_DIR / "train_progress.json"


def render_bar(frac: float, width: int = 24) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def fmt_sec(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m:02d}m {s:02d}s"


class CraftclueTurboNet(nn.Module):
    """Pure cuBLAS TF32 character-slot + self-attention + structural fusion net (no Conv1d)."""

    def __init__(
        self,
        char_vocab_size: int,
        word_vocab_size: int,
        num_domains: int,
        d_model: int = 192,
        n_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.char_emb = nn.Embedding(char_vocab_size, 48, padding_idx=0)
        self.char_pos_mlp = nn.Sequential(
            nn.Linear(8 * 48, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.char_bag_proj = nn.Linear(48, d_model)

        self.word_emb = nn.Embedding(word_vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(24, d_model)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.attn_out = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.tok_gate = nn.Linear(d_model, 1)

        self.struct_mlp = nn.Sequential(
            nn.Linear(5, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        fused_in = d_model * 2 + 128
        self.fusion_in = nn.Sequential(nn.Linear(fused_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.res_block1 = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model)
        )
        self.res_ln1 = nn.LayerNorm(d_model)
        self.res_block2 = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model)
        )
        self.res_ln2 = nn.LayerNorm(d_model)

        self.guess_head = nn.Linear(d_model, 1)
        self.domain_head = nn.Linear(d_model, num_domains)

    def forward(self, chars: torch.Tensor, toks: torch.Tensor, mask: torch.Tensor, struct: torch.Tensor):
        B, L = toks.shape

        # Pure TF32 positional + pooled character representation (zero Conv1d fallback)
        ce = self.char_emb(chars)  # [B, 8, 48]
        c_vec = self.char_pos_mlp(ce.reshape(B, -1)) + self.char_bag_proj(ce.mean(dim=1))

        # Word token self-attention + gated pooling
        pos = torch.arange(L, device=toks.device).unsqueeze(0)
        x = self.word_emb(toks) + self.pos_emb(pos)
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        key_mask = (mask < 0.5).unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(key_mask, -1e4)
        probs = torch.softmax(scores, dim=-1)
        attn = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, L, -1)
        x = self.ln1(x + self.attn_out(attn))
        x = self.ln2(x + self.ffn(x))

        gate_logits = self.tok_gate(x).squeeze(-1).masked_fill(mask < 0.5, -1e4)
        w_vec = (x * torch.softmax(gate_logits, dim=-1).unsqueeze(-1)).sum(dim=1)

        s_vec = self.struct_mlp(struct)
        h = self.fusion_in(torch.cat([c_vec, w_vec, s_vec], dim=-1))
        h = self.res_ln1(h + self.res_block1(h))
        h = self.res_ln2(h + self.res_block2(h))
        return self.guess_head(h).squeeze(-1), self.domain_head(h)


def _gpu_stat() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used", "--format=csv,noheader"],
            text=True,
            timeout=2,
        ).strip()
    except Exception:
        return "n/a"


def load_pt_chunk(paths: List[Path], device: torch.device) -> Dict[str, torch.Tensor]:
    sizes = []
    for p in paths:
        d = torch.load(p, map_location="cpu", weights_only=True)
        sizes.append(d["yg"].size(0))
        del d
    total = sum(sizes)

    chars_gpu = torch.empty((total, 8), dtype=torch.uint8, device=device)
    toks_gpu = torch.empty((total, 24), dtype=torch.int16, device=device)
    struct_gpu = torch.empty((total, 5), dtype=torch.float16, device=device)
    yg_gpu = torch.empty((total,), dtype=torch.float16, device=device)
    yd_gpu = torch.empty((total,), dtype=torch.uint8, device=device)

    off = 0
    for p in paths:
        d = torch.load(p, map_location="cpu", weights_only=True)
        n = d["yg"].size(0)
        chars_gpu[off:off + n].copy_(d["chars"])
        toks_gpu[off:off + n].copy_(d["toks"])
        struct_gpu[off:off + n].copy_(d["struct"])
        yg_gpu[off:off + n].copy_(d["yg"])
        yd_gpu[off:off + n].copy_(d["yd"])
        off += n
        del d
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()
    return {"chars": chars_gpu, "toks": toks_gpu, "struct": struct_gpu, "yg": yg_gpu, "yd": yd_gpu}


def eval_gpu_tensor(model: nn.Module, data: Dict[str, torch.Tensor], batch_size: int = 1024) -> dict:
    model.eval()
    n = data["yg"].size(0)
    mae_sum = 0.0
    dom_ok = 0
    with torch.no_grad():
        for i in range(0, n, batch_size):
            ch = data["chars"][i:i + batch_size].long()
            tk = data["toks"][i:i + batch_size].long()
            mk = (tk > 0).float()
            st = data["struct"][i:i + batch_size].float()
            yg = data["yg"][i:i + batch_size].float()
            yd = data["yd"][i:i + batch_size].long()
            pg, logits = model(ch, tk, mk, st)
            mae_sum += float((pg - yg).abs().sum().item())
            dom_ok += int((logits.argmax(dim=-1) == yd).sum().item())
    return {"mae": mae_sum / max(1, n), "domainAcc": dom_ok / max(1, n), "n": n}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-TF32 GPU-resident Craftclue trainer with live progress bar")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--resume", action="store_true", help="Resume weights from existing CraftclueTurboNet tokenle_best.pt")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU not available!"
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    _ = torch.mm(torch.zeros((32, 32), device=device), torch.zeros((32, 32), device=device))
    torch.cuda.synchronize()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    vocab = json.loads((PT_DIR / "vocab.json").read_text(encoding="utf-8"))
    manifest = json.loads((PT_DIR / "manifest.json").read_text(encoding="utf-8"))
    train_files = [PT_DIR / s.replace(".jsonl", ".pt") for s in manifest["trainShards"]]

    t0 = time.time()
    print(f"[turbo] Pinning {len(train_files)} packed shards ({manifest['trainRows']:,} train rows) to {gpu_name} ({vram_gb:.1f} GB VRAM)...", flush=True)
    train_data = load_pt_chunk(train_files, device)
    val_data = load_pt_chunk([PT_DIR / "val.pt"], device)
    test_data = load_pt_chunk([PT_DIR / "test.pt"], device)
    n_train = train_data["yg"].size(0)
    vram_used_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)
    print(f"[turbo] Pinned {n_train:,} train + {val_data['yg'].size(0):,} val + {test_data['yg'].size(0):,} test ({vram_used_mb:.1f} MB VRAM) in {time.time()-t0:.1f}s", flush=True)

    model = CraftclueTurboNet(
        char_vocab_size=len(vocab["chars"]) + 1,
        word_vocab_size=len(vocab["words"]) + 1,
        num_domains=len(vocab["domains"]),
        d_model=args.d_model,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    steps_per_epoch = max(1, (n_train + args.batch_size - 1) // args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    print(f"[turbo] Pure-TF32 CraftclueTurboNet | params={n_params:,} | batch={args.batch_size} | epochs={args.epochs} | steps={total_steps:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-4)
    reg_fn = nn.SmoothL1Loss()
    cls_fn = nn.CrossEntropyLoss()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_mae = float("inf")
    best_ckpt_path = CKPT_DIR / "tokenle_best.pt"
    if args.resume and best_ckpt_path.exists():
        prev = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        if prev.get("arch") == "CraftclueTurboNet" and prev.get("config", {}).get("d_model") == args.d_model:
            model.load_state_dict(prev["model_state"])
            best_mae = float(prev.get("metrics", {}).get("valMAE", float("inf")))
            print(f"[turbo] Resumed CraftclueTurboNet from {best_ckpt_path.name} (prev val_MAE={best_mae:.4f})", flush=True)
    history = []
    global_step = 0
    train_t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        perm = torch.randperm(n_train, device=device)
        loss_acc = torch.zeros(1, device=device)
        n_steps = 0
        mid_stat = ""

        for s_idx, i in enumerate(range(0, n_train, args.batch_size), start=1):
            idx = perm[i:i + args.batch_size]
            ch = train_data["chars"][idx].long()
            tk = train_data["toks"][idx].long()
            mk = (tk > 0).float()
            st = train_data["struct"][idx].float()
            yg = train_data["yg"][idx].float()
            yd = train_data["yd"][idx].long()

            optimizer.zero_grad(set_to_none=True)
            pg, logits = model(ch, tk, mk, st)
            loss = reg_fn(pg, yg) + 0.35 * cls_fn(logits, yd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            optimizer.step()
            scheduler.step()
            loss_acc += loss.detach()
            n_steps += 1
            global_step += 1

            if s_idx == max(1, steps_per_epoch // 2):
                torch.cuda.synchronize()
                mid_stat = _gpu_stat()

            if s_idx == 1 or s_idx % 250 == 0 or s_idx == steps_per_epoch:
                elapsed = time.time() - train_t0
                frac = global_step / total_steps
                eta = (elapsed / max(1e-6, frac)) - elapsed if frac > 0.005 else 0.0
                rows_sec = (global_step * args.batch_size) / max(0.01, elapsed)
                bar = render_bar(frac, 22)
                print(
                    f"  {bar} {frac*100:5.1f}% | Ep {epoch}/{args.epochs} ({s_idx}/{steps_per_epoch}) | "
                    f"Elapsed {fmt_sec(elapsed)} | ETA {fmt_sec(eta)} | {rows_sec:,.0f} rows/s",
                    flush=True,
                )
                PROGRESS_FILE.write_text(json.dumps({
                    "status": "running",
                    "epoch": epoch,
                    "epochs": args.epochs,
                    "step": global_step,
                    "totalSteps": total_steps,
                    "percent": round(frac * 100, 1),
                    "elapsedSec": round(elapsed, 1),
                    "etaSec": round(eta, 1),
                    "rowsPerSec": round(rows_sec),
                }, indent=2), encoding="utf-8")

        torch.cuda.synchronize()
        ep_dt = time.time() - ep_t0
        avg_loss = float(loss_acc.item()) / max(1, n_steps)
        vm = eval_gpu_tensor(model, val_data, batch_size=args.batch_size)
        throughput = n_train / max(0.01, ep_dt)

        row = {
            "epoch": epoch,
            "loss": round(avg_loss, 4),
            "valMAE": round(vm["mae"], 4),
            "valDomAcc": round(vm["domainAcc"], 4),
            "rowsPerSec": round(throughput),
            "epochSec": round(ep_dt, 1),
            "gpuMid": mid_stat,
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{args.epochs} DONE ({ep_dt:.1f}s · {throughput:,.0f} rows/s · GPU={mid_stat}) | "
            f"loss={row['loss']:.4f} | val_MAE={row['valMAE']:.4f} | val_dom_acc={row['valDomAcc']:.2%}",
            flush=True,
        )

        if vm["mae"] < best_mae:
            best_mae = vm["mae"]
            torch.save({
                "arch": "CraftclueTurboNet",
                "model_state": model.state_dict(),
                "config": {
                    "char_vocab_size": len(vocab["chars"]) + 1,
                    "word_vocab_size": len(vocab["words"]) + 1,
                    "num_domains": len(vocab["domains"]),
                    "d_model": args.d_model,
                },
                "vocab": vocab,
                "metrics": row,
            }, CKPT_DIR / "tokenle_best.pt")

    ckpt = torch.load(CKPT_DIR / "tokenle_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    tm = eval_gpu_tensor(model, test_data, batch_size=args.batch_size)
    total_sec = round(time.time() - t0, 1)
    report = {
        "device": f"CUDA ({gpu_name}, {vram_gb:.1f} GB VRAM)",
        "arch": "CraftclueTurboNet",
        "params": n_params,
        "trainRows": n_train,
        "epochs": args.epochs,
        "totalSec": total_sec,
        "bestValMAE": round(best_mae, 4),
        "test": {"mae": round(tm["mae"], 4), "domainAcc": round(tm["domainAcc"], 4), "n": tm["n"]},
        "history": history,
    }
    (CKPT_DIR / "metrics_10m.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    PROGRESS_FILE.write_text(json.dumps({
        "status": "completed",
        "epoch": args.epochs,
        "epochs": args.epochs,
        "step": total_steps,
        "totalSteps": total_steps,
        "percent": 100.0,
        "elapsedSec": total_sec,
        "etaSec": 0.0,
        "test": report["test"],
    }, indent=2), encoding="utf-8")
    print(f"\n[DONE] {render_bar(1.0)} 100.0% | Total {total_sec}s across {args.epochs} epochs | Test MAE={tm['mae']:.4f} | Test 20-Field Acc={tm['domainAcc']:.2%}", flush=True)


if __name__ == "__main__":
    main()
