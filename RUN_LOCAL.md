# RUN_LOCAL.md — run all of Revibe on a laptop, no Azure (₹0)

The backend now has two toggles (read from `.env`):

| Env var | Values | What it picks |
|---|---|---|
| `SEARCH_BACKEND` | `local` / `azure` | Chroma+BM25 on disk vs Azure AI Search |
| `LLM_PROVIDER` | `ollama` / `openai` / `azure` | chat + embeddings backend |

`local` + `ollama` = everything on this machine, no cloud, no bill.
`local` + `openai` = local search, OpenAI-key chat/embeddings (pay-per-use
pennies, better answer quality than the 7B local model). The old `azure` +
`azure` mode still works if the Azure resources exist.

> Known caveat: the **faculty / people-lookup domain calls an external
> service (ayebot)** that is not ours and is **currently down**. Faculty
> questions route correctly and then decline gracefully ("couldn't reach the
> faculty service"). This is unrelated to Azure or to local mode — don't
> debug it here.

## 0. One-time install (macOS)

```bash
# Backend deps (repo: ~/Downloads/revibe)
cd ~/Downloads/revibe
python3 -m venv .venv            # if .venv doesn't exist yet
.venv/bin/pip install -r requirements.txt

# Ollama (the ₹0 LLM runtime) + the two models (~5 GB download, once)
brew install ollama
ollama pull qwen2.5:7b           # chat / router model
ollama pull nomic-embed-text     # embedding model (768-dim)

# Frontend deps (repo: ~/Desktop/ReVibe/revibe-your-campus-compass)
cd ~/Desktop/ReVibe/revibe-your-campus-compass
npm install
```

## 1. Backend `.env` (repo root, gitignored)

Fully local, ₹0 — this is the whole file, no Azure vars needed:

```
SEARCH_BACKEND=local
LLM_PROVIDER=ollama
AUTH_JWT_SECRET=<openssl rand -hex 32>
ADMIN_USER=<pick>
ADMIN_PASS=<pick>
```

Optional overrides (defaults shown): `OLLAMA_BASE_URL=http://localhost:11434/v1`,
`OLLAMA_CHAT_MODEL=qwen2.5:7b`, `OLLAMA_EMBED_MODEL=nomic-embed-text`.

OpenAI-key variant — replace the `LLM_PROVIDER` line with:

```
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

(defaults: `OPENAI_CHAT_MODEL=gpt-4.1-mini`, `OPENAI_EMBED_MODEL=text-embedding-3-small`).

**Switching providers = rebuilding the local index** (step 2): the index
stores embeddings from one model, and 768-dim nomic vectors can't be
searched with 1536-dim OpenAI vectors. `search_backend` refuses loudly on a
mismatch rather than returning garbage.

## 2. Build the local search index (once per provider, ~5–10 min on Ollama)

Ollama must be running first (`ollama serve`, or `brew services start ollama`).

```bash
cd ~/Downloads/revibe
.venv/bin/python build_local_index.py          # all 4 domains
# or: .venv/bin/python build_local_index.py --domain admission --fresh
```

Source of truth is `backups/search/<domain>-index-docs.json` — the exact
chunks that served production, exported from Azure before teardown and
committed to git (academics 714, admission 561, careers 97, ecell 47).
Output lands in `data/local_index/` (gitignored; rebuild anytime).

## 3. Start both

```bash
# Terminal 1 — Ollama (skip if already running as a service)
ollama serve

# Terminal 2 — backend on :8000
cd ~/Downloads/revibe
.venv/bin/python -m uvicorn api:app --port 8000

# Terminal 3 — frontend on :8080 (Vite defaults VITE_API_URL to
# http://localhost:8000, so no env needed for local)
cd ~/Desktop/ReVibe/revibe-your-campus-compass
npm run dev
```

Open the URL Vite prints (usually http://localhost:8080). The footer should
say "Connected · Live Revibe backend".

Smoke test without the frontend:

```bash
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"What is the B.Tech AI fee?"}' | python3 -m json.tool | head -30
```

## 4. What's different from the Azure version (honest list)

- **Answer + routing quality**: qwen2.5:7b is a good 7B model but below
  GPT-4.1-mini. Routing confidences shift (fresh embedding space), answers
  are a bit less polished, and the first question after startup is slow
  while the model loads into RAM (~6 GB needed). `LLM_PROVIDER=openai`
  removes this gap for pennies.
- **Hybrid search**: Azure fused BM25+vector server-side; locally it's
  Chroma (vector) + rank_bm25 fused by reciprocal-rank fusion. Retrieval is
  comparable on this corpus but not bit-identical — expect occasional
  different chunk picks.
- **Old feedback examples go dormant on Ollama**: the 6 feedback records in
  `backups/appdata/feedback.jsonl` carry Azure 1536-dim embeddings; under
  nomic (768-dim) they're incomparable and are skipped (feedback_store
  guards on dimension). New thumbs collected locally work immediately.
- **Faculty domain**: external ayebot service, currently down (see caveat
  above) — identical behavior cloud or local.
- Admin dashboard (revibe-dashboard SWA) can also run from its repo with
  `npm run dev` against the same backend if needed.

## 5. Restore the runtime app state (optional)

Fresh clones start with empty feedback/users. To restore the pre-teardown
state, copy from the committed backup:

```bash
cd ~/Downloads/revibe
mkdir -p data/feedback
cp backups/appdata/feedback.jsonl data/feedback/feedback.jsonl
# escalations/custom-domain state live in backups/appdata/ too if needed
```

(`users.json` was deliberately NOT committed — password hashes. Recreate
accounts via the admin dashboard, or copy it manually if you still have
`backups/local-only/users.json` on this machine.)
