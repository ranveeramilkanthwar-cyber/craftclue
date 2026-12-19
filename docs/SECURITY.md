# Security, Visitor Persistence & Data Protection

Craftclue prevents trivia dataset scraping, client-side answer inspection, brute-force attacks, and personal data exposure while remaining runnable out-of-the-box from a fresh clone of `main`.

## 1. Zero Plaintext Answers in HTTP Traffic or Public Repo

- **Encrypted `4,382,035`-Clue Chunked Vault (`vault.py`, `data/web_chunks/`):**
  Raw JS/JSONL clue packs (`js/dataset_*.js`, `gpu_pipeline/data/*.jsonl`) are excluded via `.gitignore`. Instead, the repository ships `data/web_chunks/` (`84` compact `.ccw` files compressed with `zlib` level 9 and XOR-masked with Mulberry32, **`77.0 MB` total**), carrying all **`4,382,035`** clues across `20` fields cleanly without plaintext exposure. `vault.seal_vault` / `open_vault` (`CCV1` HMAC-SHA256 CTR + SHA-256 tag) remains available via `CRAFTCLUE_VAULT_KEY`.
- **Stubbed Browser Pack (`server.py` `STUBBED_DATASET_ROUTES`):**
  When served through `server.py`, requests to `/js/vault_pack.js` (and legacy `/js/dataset_*.js` routes) are intercepted and served as empty arrays (`window.TOKENLE_DATASET_A=[];`), keeping the full trivia database exclusively server-side.
- **Server-Authoritative Rounds:**
  - `GET /api/round/new` returns only `{ roundId, len, domain, difficulty, q, code, reason }`.
  - The full entry JSON (including `word` and `def`) is encrypted with `security.encrypt_text(...)` and stored in `rounds.payload_enc` inside `craftclue.db`.
  - `POST /api/round/guess` verifies the player's guess server-side and returns `answer` + `def` **only** once `won` or `lost` becomes `True`.

## 2. Cryptographic Primitives (`security.py`)

All primitives use Python 3's standard library (`hashlib`, `hmac`, `secrets`, `base64`):

| Mechanism | Details |
|---|---|
| **Master Secret Derivation** | Reads `CRAFTCLUE_SECRET` env var (>= 32 chars) or generates 32 random bytes in `.craftclue_secret` (gitignored); derives subkeys `ENC_KEY`, `MAC_KEY`, `IP_KEY`, and `SESS_KEY` via domain-separated HMAC-SHA256 |
| **Password Hashing** | `hash_password` / `verify_password`: `hashlib.scrypt(..., n=16384, r=8, p=1, dklen=32)` with 16-byte random salt and `hmac.compare_digest` |
| **Authenticated Encryption** | `encrypt_text` / `decrypt_text`: 16-byte random `nonce` + HMAC-SHA256 CTR stream + SHA-256 MAC tag (`Encrypt-then-MAC`) |
| **Returning Visitor Memory** | `HttpOnly; SameSite=Lax` signed session cookie (`cc_sess`) verified via `verify_session`; fallback matching by `hash_ip(ip)` (`HMAC-SHA256` truncated to 32 hex chars — raw IPs are never persisted in SQLite) |
| **Rate Limiting & Headers** | `SlidingWindowRateLimiter`: `240 req/min` GET API, `120 req/min` POST guess/hint, `25 req/min` auth routes; strict CSP + `X-Content-Type-Options: nosniff` + `X-Frame-Options: DENY` |
