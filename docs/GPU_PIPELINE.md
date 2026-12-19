# Craftclue GPU Dataset & Training Pipeline

Craftclue trains a dual-head neural model (`CraftclueNet` / `CraftclueTurboNet`) on **NVIDIA RTX 5050 Laptop GPU (Blackwell `sm_120`, 8 GB VRAM)** using PyTorch `2.7.1+cu128`, designed specifically for strict host-RAM / zero-pagefile memory constraints while scanning millions of trivia, crossword, and lexical clues.

## Pipeline Architecture

```mermaid
flowchart TD
    Raw["Raw Sources (~14.37M scanned rows)\nJeopardy, CrosswordQA, more_crosswords,\njeggers/crosswords, NYT-Crossword, Open English WordNet 2023"] --> Shards["gpu_pipeline/build_10m_shards.py\n64 MB Bloom deduplication -> 4.64M unique clues"]
    Shards --> PT["gpu_pipeline/pack_shards_pt.py\nMulti-process pure-stdlib packing -> 288.4 MB binary .pt"]
    Shards --> DB["gpu_pipeline/build_clue_db.py\nContiguous (domain, len) buckets -> SQLite O(1) clues.db"]
    PT --> Turbo["gpu_pipeline/train_gpu_turbo.py\nPure-TF32 GPU-resident trainer -> 96.24% test acc"]
    Turbo --> Server["server.py + tokenle_model.py\nLive adaptive coach + difficulty predictor"]
```

## Corpus & Deduplication Summary

- **Scanned Raw Input Rows:** `14,365,875` across Jeopardy, CrosswordQA (`train` + `valid`), `more_crosswords`, `jeggers/crosswords`, NYT Crosswords, and Open English WordNet 2023.
- **Unique Deduplicated 4–8 Letter Clues:** `4,643,115` (via compact in-memory 64 MB Bloom filter in `build_10m_shards.py`).
- **Packed Shards (`shards_pt/`):** `17` training shards (`4,182,035` rows) + `val.pt` (`100,000` rows) + `test.pt` (`100,000` rows), total `288.4 MB`, word vocabulary `24,576`.
- **Server Clue Index (`build_clue_db.py`):** Orders rows by `(domain, len)` so every filter permutation maps to one contiguous `[min_id, max_id]` primary-key range in `clues.db`, allowing `O(1)` sampling with sub-millisecond reads in `< 35 MB` RAM.

## Model Architectures

| Model | Encoders | Dual Heads | Checkpoint |
|---|---|---|---|
| `TokenleNet` (`train_gpu.py`) | Character BiGRU + masked mean clue pooling + structural MLP | Expected guesses (`SmoothL1Loss`) + 20-field classifier (`CrossEntropyLoss`) | Auto-loaded fallback |
| `CraftclueNet` (`train_10m_streaming.py`) | Multi-scale Conv1d (`k=2,3,4`) + gated clue attention + structural MLP | Expected guesses + 20-field classifier | Streaming fallback (`val MAE=0.0923`, `88.79%` dom acc) |
| `CraftclueTurboNet` (`train_gpu_turbo.py`) | Pure cuBLAS TF32 char-slot MLP + 4-head masked self-attention + residual fusion blocks (`5,522,390` params) | Expected guesses + 20-field classifier | **`gpu_pipeline/checkpoints/tokenle_best.pt`** (`21.54 MB`, **`val MAE=0.0287`**, **`test MAE=0.0247`**, **`96.24%` test 20-field acc**) |

## Reproducing Locally

```powershell
# 1. Create Python 3.11 environment & install CUDA 12.8 PyTorch (Blackwell sm_120)
uv venv .venv --python 3.11
uv pip install --python .\.venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128

# 2. Build or stream sharded training data
.\.venv\Scripts\python.exe gpu_pipeline\build_10m_shards.py
.\.venv\Scripts\python.exe gpu_pipeline\pack_shards_pt.py
.\.venv\Scripts\python.exe gpu_pipeline\build_clue_db.py

# 3. Train on GPU & inspect live completion bars
.\.venv\Scripts\python.exe gpu_pipeline\train_gpu_turbo.py --epochs 3 --batch-size 2048 --lr 2e-3
.\.venv\Scripts\python.exe gpu_pipeline\status_bar.py
```
