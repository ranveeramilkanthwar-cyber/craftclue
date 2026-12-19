# Craftclue — Dataset & RTX 5050 GPU Training Pipeline

This pipeline streams multi-source encyclopedic, crossword, and lexical corpora into deduplicated **4–8 letter single-word clues** across all **20 world fields**, trains **`TokenleNet` / `CraftclueNet` / `CraftclueTurboNet`** (dual-head difficulty regression + 20-class domain classification) on CUDA GPUs (including **NVIDIA RTX 5050 Blackwell `sm_120`** with `PyTorch 2.7+ cu128` TF32), builds compact `.pt` tensor shards and O(1) SQLite buckets (`clues.db`), and serves trained checkpoints live through `server.py`.

## Hardware Notes
- **GPU:** NVIDIA RTX 5050 Laptop GPU (`8 GB VRAM`, Blackwell `sm_120`) requires PyTorch 2.7+ compiled with CUDA 12.8 (`cu128`).
- **Python:** Use Python 3.11 (`uv venv .venv --python 3.11`).
- **Windows Virtual Memory:** If virtual commit memory is capped on low-pagefile Windows setups, enabling **Automatically manage paging file size** under `sysdm.cpl -> Advanced -> Performance Settings -> Virtual memory` gives CUDA DLLs and large shard scripts extra headroom.

## One-Click Automated Run

```powershell
Set-ExecutionPolicy -Scope Process Bypass; .\run_wiki_and_train.ps1
```

## Step-by-Step Manual Run

```powershell
# 1. Create clean Python 3.11 venv with uv
uv venv .venv --python 3.11
$PY = ".\.venv\Scripts\python.exe"

# 2. Install CUDA 12.8 PyTorch (Blackwell sm_120) + Hugging Face datasets
uv pip install --python $PY torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $PY datasets pyarrow

# 3. Verify GPU detection
& $PY -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. Stream Wikipedia clues (no 20 GB download!)
& $PY gpu_pipeline/download_wikipedia.py --max-clues 8000 --max-per-domain 500 --browser-cap 1800

# 5. Build stratified train/val/test splits
& $PY gpu_pipeline/dataset_builder.py --merge-jsonl gpu_pipeline/data/wikipedia_clues.jsonl

# 6. Train TokenleNet on RTX 5050 GPU (bf16 AMP + TF32)
& $PY gpu_pipeline/train_gpu.py --epochs 45 --batch-size 128 --lr 2e-3

# 7. Launch website connected to your trained GPU model
& $PY server.py
# Open http://127.0.0.1:8000
```

## Quick Browser-Only Wikipedia Refresh (No Python/PyTorch Needed)

```powershell
node scripts/fetch_wikipedia.js 55
```

This fetches clean Wikipedia definitions over HTTPS and writes both `js/dataset_wiki.js` and `gpu_pipeline/data/wikipedia_clues.jsonl`.
