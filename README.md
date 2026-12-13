# Revibe

### 🚪 One Front Door for Everything

A single campus/enterprise assistant that **detects a query's intent, routes it to the right domain of knowledge, and asks to clarify when it isn't sure** — so people stop hunting across portals, PDFs, and departments for one answer.

[![Backend](https://img.shields.io/badge/backend-FastAPI-009688)]()
[![Frontend](https://img.shields.io/badge/frontend-React%2019%20%2B%20Vite-61DAFB)]()
[![Language](https://img.shields.io/badge/python-3.9-3776AB)]()
[![LLM](https://img.shields.io/badge/LLM-Azure%20OpenAI%20%7C%20Ollama-5A2D81)]()
[![Runs%20Local](https://img.shields.io/badge/runs-100%25%20local%20(%E2%82%B90)-success)]()

> 🏆 **Microsoft Innovate 2026 Hackathon — Bennett University · Team 132 · 1st Runner-Up**

---

## 🎥 Demo

[▶️ **Watch the demo video**](REPLACE_WITH_DRIVE_LINK)

> _The demo walks through intent routing, grounded answers with citations, the faculty lookup via Ayebot, and the login-gated feedback that teaches the router live._

<!-- NOTE: the recorded demo (revibe_demo.mp4, ~106 MB) exceeds GitHub's 100 MB
     file limit, so it is NOT committed to the repo. Upload it to Google Drive
     (share: "anyone with the link"), then replace REPLACE_WITH_DRIVE_LINK above. -->

---

## The Problem

Campuses and enterprises scatter their knowledge across dozens of portals, PDFs, and departments. A student asking *"what's the B.Tech AI fee, and when do classes start?"* has to know **which** office owns **which** half of the answer before they can even ask. Generic chatbots either hallucinate or dump everything into one undifferentiated model with no idea who actually owns the truth.

## The Solution

Revibe is a **router, not a monolith**. One conversational front door reads the user's intent, decides which domain specialist should answer (admissions, academics, placements, faculty, …), and forwards the question to a **grounded** specialist that answers **only** from that domain's sources and cites them. When the intent is ambiguous it asks a clarifying question instead of guessing; when it's off-topic it says what it *does* cover. Domains can be added, removed, enabled, or disabled at runtime — no redeploy.

---

## How It Works

Every question flows through a three-band routing policy before any specialist is called:

```mermaid
flowchart TD
    Q[User question] --> R{LLM classifier + embedding<br/>fused confidence}
    R -->|≥ 0.70 ROUTE| S[Domain specialist]
    R -->|0.45–0.70 CLARIFY| C[Ask a clarifying question]
    R -->|&lt; 0.45 / none FALLBACK| F[Explain what Revibe covers]

    S --> A1[Admissions &amp; Fees]
    S --> A2[Academics &amp; Policies]
    S --> A3[Placements &amp; Careers]
    S --> A4[Faculty Lookup]
    S --> A5[Custom domains<br/>e.g. E-Cell]

    A1 --> RAG[Hybrid search BM25 + vector<br/>→ grounded answer + citations]
    A2 --> RAG
    A3 --> RAG
    A5 --> RAG
    A4 --> AYE[External Ayebot service<br/>SSE stream → faculty card + matches]

    RAG --> OUT[Answer + sources + reasoning trace]
    AYE --> OUT
```

1. **Intent detection & routing.** The orchestrator classifies the question against a domain registry using an LLM classifier, then **fuses** two signals into one confidence score: the LLM's own confidence (weight 0.7) and the cosine similarity of the question to each domain's profile (weight 0.3). A disagreement penalty and a proper-noun agreement floor keep borderline and person-name queries honest.
2. **Three-band policy.** `≥ 0.70` → **route** to the specialist · `0.45–0.70` → **clarify** · below that (or domain `none`) → a **fallback** that lists what Revibe can help with. Multi-domain questions fan out to several specialists.
3. **Grounded domain answers.** Each RAG specialist embeds the question, runs **hybrid search** (BM25 keyword + vector, fused by reciprocal-rank fusion locally, or Azure AI Search server-side), and generates an answer **only** from the retrieved chunks — with inline `[n]` citations that become clickable links in the UI. It never invents fees, dates, or figures.
4. **Faculty lookup → Ayebot.** The faculty intent calls an **external** service, Ayebot (`POST https://api.ayebot.in/api/chat`), streams its Server-Sent-Events response, and renders the returned faculty card + matches inside Revibe's own UI. The adapter is fault-tolerant: any failure degrades to a graceful "couldn't reach the faculty service" decline instead of a crash.
5. **Explainability.** Every answer carries a `reasoning_trace` (understand → route → retrieve → compose) and a confidence breakdown, surfaced in the UI.
6. **Live learning.** A logged-in user's 👍/👎 is stored with the question's embedding; confirmed routes become few-shot examples the orchestrator matches future questions against — the router gets better from real use.

---

## Features

- **Intent-aware routing** with a tunable three-band policy (route / clarify / fallback) and multi-domain fan-out.
- **Confidence fusion** of LLM judgment and embedding similarity, with disagreement penalty and agreement floor — surfaced as an explainable reasoning trace.
- **Grounded RAG specialists** (Admissions, Academics, Placements) that answer only from sources and cite them inline.
- **Faculty lookup** via the external **Ayebot** SSE service, rendered as rich faculty cards in-app, with session continuity for follow-ups.
- **Runtime domain management** — add / remove / enable / disable domains by configuration at runtime, including **removable-and-restorable built-ins**; custom RAG or external domains connect **without persisting any secrets**.
- **Accounts & sessions** — bcrypt-hashed passwords, stateless JWT sessions, self-service register + login.
- **Login-gated feedback** (anti-poisoning) that drives **live few-shot learning** of the router.
- **Human escalation** with an **admin review queue**.
- **Provider-switchable & cloud-optional** — run **100% locally (₹0)** on Ollama + Chroma, or on Azure OpenAI + Azure AI Search, flipped by two env vars.
- **Routing regression eval harness** (`eval_routing.py`) guarding a 97% confidence-band / 100% routing-accuracy baseline.

---

## Tech Stack

**Backend** — Python 3.9 · [FastAPI](https://fastapi.tiangolo.com/) + Uvicorn · OpenAI SDK (Azure OpenAI / OpenAI / Ollama, provider-switchable) · [ChromaDB](https://www.trychroma.com/) + [`rank_bm25`](https://pypi.org/project/rank-bm25/) for local hybrid search · Azure AI Search (cloud mode) · bcrypt + PyJWT for auth · `requests` for the Ayebot SSE client.

**Frontend** — TypeScript · [React 19](https://react.dev/) · [TanStack Router / Start](https://tanstack.com/) · [Vite](https://vitejs.dev/) · [Tailwind CSS v4](https://tailwindcss.com/) · [Radix UI](https://www.radix-ui.com/) (shadcn-style components) · [Streamdown](https://www.npmjs.com/package/streamdown) for Markdown rendering · Recharts · Motion · lucide-react · Zod + React Hook Form.

**LLM / retrieval** — Azure OpenAI `gpt-4.1-mini` + `text-embedding-3-small` (cloud) **or** Ollama `qwen2.5:7b` + `nomic-embed-text` (local).

---

## Architecture

```
┌──────────────────────────┐        ┌───────────────────────────────────────────┐
│  React + Vite frontend    │  HTTP  │  FastAPI backend (api.py)                   │
│  (chat UI, citations,     │ ─────► │   • /ask        orchestrator.answer()       │
│   faculty cards, feedback)│        │   • /auth/*     register · login · me       │
└──────────────────────────┘        │   • /feedback   login-gated, teaches router │
                                     │   • /escalate   + /admin/* review queue     │
                                     │   • /admin/domains  runtime add/remove/toggle│
                                     └───────────────┬─────────────────────────────┘
                                                     │
                       ┌─────────────────────────────┼──────────────────────────────┐
                       ▼                             ▼                               ▼
              orchestrator.py                 RAG specialists               ayebot_adapter.py
        (LLM classify + fuse + band)   admission / academics / careers     (faculty → external
                                        → search_backend (local Chroma      Ayebot SSE service)
                                          +BM25  |  Azure AI Search)
                                        → llm_provider (Ollama|OpenAI|Azure)
```

---

## Getting Started — Run Locally (₹0, no cloud)

Two env toggles decide where search and the LLM run: `SEARCH_BACKEND` (`local`/`azure`) and `LLM_PROVIDER` (`ollama`/`openai`/`azure`). `local` + `ollama` keeps everything on your machine.

### Prerequisites
- Python 3.9+ and Node.js 18+
- [Ollama](https://ollama.com/) (for the free, fully-local LLM path)

### 1. Backend

```bash
cd revibe
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Local LLM runtime + models (~5 GB, one-time)
brew install ollama
ollama pull qwen2.5:7b          # chat / router model
ollama pull nomic-embed-text    # embedding model
```

Create `.env` in the repo root (gitignored):

```env
SEARCH_BACKEND=local
LLM_PROVIDER=ollama
AUTH_JWT_SECRET=<openssl rand -hex 32>
# Optional: seed an admin account for the review queue / domain toggles
# ADMIN_USER=admin
# ADMIN_PASS=<pick a strong one>
```

Build the local search index (once), then start the API:

```bash
ollama serve                              # or: brew services start ollama
.venv/bin/python build_local_index.py     # builds all domains from backups/search/
.venv/bin/python -m uvicorn api:app --port 8000
```

Smoke test:

```bash
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"What is the B.Tech AI fee?"}'
```

### 2. Frontend

```bash
cd ../revibe-your-campus-compass      # the React/Vite app
npm install
npm run dev                           # Vite serves on http://localhost:5173
```

The chat footer should read **"Connected · Live Revibe backend"**. To use the feedback demo, register an account in the login dialog (feedback is login-gated).

> **Cloud (Azure) mode** is still supported: set `SEARCH_BACKEND=azure` + `LLM_PROVIDER=azure` and the `AZURE_OPENAI_*` / `AZURE_SEARCH_*` vars. See [`RUN_LOCAL.md`](RUN_LOCAL.md) for the full local guide and the honest local-vs-cloud differences.

---

## Project Layout

| Path | What it is |
|---|---|
| `api.py` | FastAPI app — all HTTP endpoints |
| `orchestrator.py` | Intent classification, confidence fusion, three-band routing |
| `admission_agent.py` · `academics_agent.py` · `careers_agent.py` | Grounded RAG specialists |
| `rag_agent_factory.py` · `custom_domains.py` · `domains.py` | Runtime/custom domain registry |
| `ayebot_adapter.py` | External faculty-lookup (Ayebot SSE) client |
| `search_backend.py` · `llm_provider.py` | Provider-switchable retrieval & LLM layers |
| `build_local_index.py` | Builds the local Chroma + BM25 index |
| `auth_store.py` · `feedback_store.py` · `escalation_store.py` | Accounts, learning feedback, escalations |
| `eval_routing.py` · `eval_resolution.py` | Routing regression + resolution evals |

---

## Team & Credits

**Team 132 — Bennett University**, Microsoft Innovate 2026 Hackathon.
🏆 **1st Runner-Up.**

Built by **[Suryesh Pandey](https://github.com/SuryeshPandey)** and team. Faculty data served by the external **Ayebot** service.

---

<sub>Revibe — one front door for everything. Answers are grounded in real sources and cited; the assistant asks before it guesses.</sub>
