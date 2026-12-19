# Craftclue Architecture Overview

Craftclue is a multi-field 4–8 letter clue-based Wordle studio built with a thin zero-dependency vanilla frontend (`index.html`, `exact.css`, `js/`), an encrypted & server-authoritative Python HTTP backend (`server.py`, `db.py`, `security.py`, `vault.py`), and a PyTorch GPU adaptive pipeline (`tokenle_model.py`, `gpu_pipeline/`).

## End-to-End Request & Gameplay Flow

```mermaid
flowchart LR
    Browser["Browser Client\n(index.html + exact.css + js/exact.js)"] -->|GET /api/round/new\nHttpOnly cc_sess cookie| Server["server.py\nHighPerfThreadingServer"]
    Server --> RateLimit["SlidingWindowRateLimiter\nPer-IP (hashed HMAC)"]
    Server --> AuthDB["db.py\nSQLite WAL (users, domain_stats, history, rounds)"]
    Server --> Selector["pick_fast_entry\nBeta-Posterior + GPU Model"]
    Selector -->|Local massive DB| CluesDB["gpu_pipeline/data/clues.db\nO(1) contiguous (domain, len) ID buckets"]
    Selector -->|Repo fallback| Vault["vault.py\nEncrypted data/web_chunks/ (4,382,035 clues in 84 .ccw chunks)"]
    Server -->|Encrypted round payload\n(no answer word exposed)| Browser
    Browser -->|POST /api/round/guess| Server
    Server -->|Two-pass Wordle evals\nAnswer revealed only on win/loss| Browser
```

## Directory & Module Guide

| Path | Role |
|---|---|
| `index.html`, `exact.css`, `js/exact.js` | Responsive 4–8 tile studio UI with animated `C R A F T / C L U E` intro, 3 handcrafted palettes (`Sunlit Paper`, `Warm Espresso`, `Twilight Plum`), Colorblind mode, Web Audio SFX, 20-field drawer, and Stats/History/Account modal |
| `js/evaluator.js` | Shared two-pass duplicate-safe Wordle tile evaluator and keyboard precedence calculator for lengths `4`–`8` |
| `js/words.js` | Client-side 5-letter validation lexicon |
| `js/vault_pack.js` | Obfuscated offline fallback bundle decoded only when opened directly from `file://`; stubbed empty by `server.py` over HTTP |
| `server.py` | Multi-threaded HTTP server (`ThreadingHTTPServer` with `daemon_threads = True`, queue `1024`, gzip compression, CSP headers, and stubbed `/js/vault_pack.js`) |
| `db.py` | Thread-local SQLite WAL database persisting returning guests (cookie + HMAC IP), registered `scrypt` users, per-domain Beta mastery parameters, encrypted active rounds, and solve history |
| `security.py` | Pure stdlib cryptographic primitives (`scrypt` password hashes, HMAC session cookies, hashed IP keys, Encrypt-then-MAC envelopes, rate limiter) |
| `vault.py`, `scripts/pack_4m_chunks.py` | Packs & reads all **`4,382,035`** clues (`zlib` L9 + Mulberry32 XOR across `84` compact `.ccw` chunks, `77.0 MB`) so zero plaintext question/answer tables are exposed in git while `main` and GitHub Pages serve the exact local clue count |
| `data/web_chunks/` | Compressed binary clue chunk pool (`4,382,035` clues) loaded automatically by `server.py` on `main` when `clues.db` is absent, and streamed on-demand in browser Pages mode |
| `tokenle_model.py` | Adaptive Beta-Posterior selector (`AdaptiveTokenleModel`) with automatic PyTorch GPU checkpoint inference (`_try_load_gpu_model`) |
| `gpu_pipeline/` | Sharded millions-row corpus builder (`build_10m_shards.py`), parallel tensor packer (`pack_shards_pt.py`), O(1) clue DB indexer (`build_clue_db.py`), streaming trainer (`train_10m_streaming.py`), and GPU-resident trainer (`train_gpu_turbo.py`) |

## Gameplay & Adaptive Field Engine

- **20 Real-World Domains (`DOMAIN_META`):** `ai`, `python`, `cyber`, `physics`, `chemistry`, `space`, `biology`, `medical`, `math`, `engineering`, `finance`, `law`, `history`, `geo`, `psych`, `literature`, `arts`, `music`, `sports`, and `food`, plus `all`.
- **Flexible Lengths:** Startup and drawer controls support `4`, `5`, `6`, `7`, `8`, or `Any` (`random`).
- **4 Modes:** `Clue Mode`, `Pure Grid`, `Smart Coach` (selects candidate words using domain Beta mastery $\alpha / (\alpha + \beta)$ and difficulty estimates), and `90s Blitz`.
- **Server-Authoritative Security:** `/api/round/new` omits `word` and `def` from the HTTP response; answers remain encrypted inside SQLite `rounds.payload_enc` until the round ends (`won` or `lost`), preventing DevTools/network inspection cheats.
