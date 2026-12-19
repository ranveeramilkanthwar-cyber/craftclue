# Craftclue — Multi-Field Clue Word Puzzle Studio

> A tactile, server-authoritative **4–8 letter clue-based Wordle studio** spanning **20 real-world domains**, featuring handcrafted letterpress themes, animated letter canvases, encrypted trivia storage, returning-visitor accounts, and an optional PyTorch CUDA adaptive pipeline.

![Craftclue Studio Hero Showcase](docs/images/craftclue-hero-dashboard.jpg)

---

## Highlights

- **Play Any Length (`4`–`8` or `Any`) & Any World Field (`All Fields` + `20` Domains):** Covers `AI & ML`, `Python`, `Cybersecurity`, `Physics`, `Chemistry`, `Astronomy & Space`, `Biology`, `Medicine`, `Math`, `Engineering`, `Finance`, `Law`, `History`, `Geography`, `Psychology`, `Literature`, `Visual Arts`, `Music`, `Sports`, and `Food`.
- **Handcrafted Editorial UI (`index.html`, `exact.css`, `js/exact.js`):**
  - Animated `C R A F T / C L U E` intro with instant length and field pickers
  - Three palettes (**Sunlit Paper**, **Warm Espresso**, **Twilight Plum**) plus a **Colorblind** accessible toggle
  - Dual-canvas background letterpress tiles & win celebration sparks + Web Audio wooden key/tile sound effects
  - Four modes: **Clue Mode**, **Pure Grid**, **Smart Coach**, and **90s Blitz**
- **Encrypted `4,382,035`-Clue Corpus & Authoritative Backend (`server.py`, `vault.py`, `security.py`, `db.py`):**
  - Public repository stores **all `4,382,035` clues** inside `data/web_chunks/` (`84` zlib-compressed & XOR-obfuscated `.ccw` binary chunks totaling `77.0 MB`, each `< 2 MB`) — **zero plaintext trivia JSON arrays in git**, shared identically by both `python server.py` on `main` and GitHub Pages browser streaming via `DecompressionStream`
  - `server.py` intercepts `/js/vault_pack.js` over HTTP (`window.TOKENLE_DATASET_A=[];`), keeps target words & clues strictly server-side, encrypts in-flight rounds inside SQLite WAL (`db.py`), and reveals answers only when a round finishes
  - Remembers returning visitors via signed `HttpOnly` session cookies (`cc_sess`) + HMAC-hashed IP fallback + full `scrypt` Login/Signup accounts and personal solve journal
- **PyTorch GPU Adaptive Pipeline (`tokenle_model.py`, `gpu_pipeline/`):**
  - Streaming multi-million-row Bloom-deduplicated shard builder (`gpu_pipeline/build_10m_shards.py`), parallel `.pt` packer (`pack_shards_pt.py`), O(1) contiguous ID database builder (`build_clue_db.py`, `4,382,035` clues), and live pipeline dashboard (`gpu_pipeline/status_bar.py`)
  - Pure cuBLAS TF32 GPU-resident trainer (`CraftclueTurboNet`, `5,522,390` params, up to `57,264 rows/s` on RTX 5050) achieving **`val MAE = 0.0287`**, **`test MAE = 0.0247`**, and **`96.24%`** 20-field test classification accuracy across `100,000` held-out clues (`gpu_pipeline/checkpoints/metrics_10m.json`)

![Craftclue Themes, 20 World Fields & Mastery Modal](docs/images/craftclue-themes-modes.jpg)

---

## System Architecture & Security

![Craftclue Architecture Diagram](docs/images/architecture-diagram.svg)

![Craftclue Encrypted Vault & Pipeline Diagram](docs/images/security-vault-diagram.svg)

<details>
<summary>Detailed Architecture, Security & GPU Pipeline Documentation</summary>

- [**System Architecture Overview**](docs/ARCHITECTURE.md) — module breakdown, request flow, adaptive coach scoring, and 20-field domain taxonomy.
- [**Security & Encrypted Vault Design**](docs/SECURITY.md) — `CCV1` binary envelope specification, `scrypt` auth, hashed-IP guest memory, anti-DevTools answer sealing, and rate limiting.
- [**GPU Dataset & Training Pipeline**](docs/GPU_PIPELINE.md) — `14.37M`-row streaming deduplication (`4.64M` unique clues), binary `.pt` packing, `clues.db` O(1) bucket indexing, and CUDA `sm_120` training.
- [**Pipeline Quickstart Notes**](gpu_pipeline/README.md) — local setup notes for Python 3.11 + CUDA 12.8 PyTorch.

</details>

---

## Quick Start (Runs Directly on `main`)

No external dependencies are needed to run the web server with the encrypted vault (`Python 3.10+` stdlib only):

```powershell
# Clone repository
git clone https://github.com/ranveeramilkanthwar-cyber/craftclue.git
cd craftclue

# Start the server (automatically opens data/clues_vault.ccv & loads GPU model if available)
python server.py
```

Open **`http://127.0.0.1:8000`** in your browser.

### Optional: Custom Vault Key & Production Secret

```powershell
$env:CRAFTCLUE_SECRET = "replace-with-a-long-random-32plus-char-passphrase"
$env:CRAFTCLUE_VAULT_KEY = "optional-custom-vault-envelope-passphrase"
python server.py
```

### Optional: Build Full Millions-Row Local Clue Index & Retrain on CUDA GPU

```powershell
uv venv .venv --python 3.11
uv pip install --python .\.venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128

.\.venv\Scripts\python.exe gpu_pipeline\build_10m_shards.py
.\.venv\Scripts\python.exe gpu_pipeline\pack_shards_pt.py
.\.venv\Scripts\python.exe gpu_pipeline\build_clue_db.py
.\.venv\Scripts\python.exe gpu_pipeline\train_10m_streaming.py --epochs 1 --batch-size 256 --lr 2.5e-3
```

---

## Repository Layout

| Path | Description |
|---|---|
| `index.html`, `exact.css` | Single-page editorial UI shell, 3 living color themes, responsive 4–8 tile layout |
| `js/exact.js`, `js/evaluator.js`, `js/words.js` | Frontend game state machine, canvas animations, Web Audio SFX, two-pass Wordle evaluator |
| `js/vault_pack.js` | Instant obfuscated bootstrap pack (`600` GPU-scored clues in `241.8 KB` for fast boot on GitHub Pages / `file://`, stubbed empty by `server.py`) |
| `data/web_chunks/` | `84` compressed XOR-obfuscated `.ccw` binary chunks (`77.0 MB` total) holding **all `4,382,035` clues** across all 20 fields, used directly by both `server.py` on `main` and GitHub Pages streaming |
| `scripts/pack_4m_chunks.py` | Packs all `4,382,035` clues from `clues.db` into `data/web_chunks/` |
| `server.py`, `db.py`, `security.py`, `vault.py` | High-concurrency server, SQLite WAL storage, `scrypt` auth, HMAC session cookies & vault crypto |
| `tokenle_model.py` | Adaptive Beta-Posterior selector + automatic GPU checkpoint inference loader |
| `gpu_pipeline/` | Streaming 10M+ corpus shard builder, parallel tensor packer, `clues.db` indexer & PyTorch trainers |
| `scripts/` | Vault packager (`build_encrypted_vault.py`), dataset utilities & Wikipedia clue fetcher |
| `docs/` | Detailed architecture, security & GPU pipeline docs (`ARCHITECTURE.md`, `SECURITY.md`, `GPU_PIPELINE.md`) + `docs/images/` visuals |

---

## Security Design Checklist

- [x] Raw plaintext datasets (`js/dataset_*.js`, `gpu_pipeline/data/raw/`, `*.jsonl`, `clues.db`) excluded via `.gitignore`
- [x] Secrets & runtime DBs (`.craftclue_secret`, `craftclue.db*`, `.venv/`) excluded via `.gitignore`
- [x] Active puzzle words & definitions stay server-side until win/loss (`/api/round/new` never exposes answers)
- [x] Per-IP HMAC hashing & `HttpOnly` signed session cookies preserve returning visitor history safely
