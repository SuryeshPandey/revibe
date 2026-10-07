#!/usr/bin/env python3
"""
FastAPI backend exposing the Revibe orchestrator over HTTP.

Run:  uvicorn api:app --reload --port 8000

All Azure keys stay server-side (loaded from .env by the orchestrator and
specialists); no secret is ever included in a response. Errors return a
generic 500 body — no stack traces or internals to the client.
"""

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import citations
import orchestrator

# --------------------------------------------------------------------------- #
# CONFIG                                                                       #
# --------------------------------------------------------------------------- #

app = FastAPI(title="Revibe API", version="0.1.0")

# Deployed origins come from ALLOWED_ORIGINS (comma-separated, e.g. the Static
# Web Apps URL); unset means no deployed origin yet. The localhost regex stays
# so the Vite dev server can move ports (Lovable rework no longer pins one)
# without CORS preflights failing.
_allowed_origins = [
    o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


from typing import Optional


class AskRequest(BaseModel):
    question: str
    # Per-conversation context echoed back by the frontend:
    # {"last_specialist": "<domain key>", "last_ayebot_session_id": "..."}
    context: Optional[dict] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest):
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=422, detail="question is empty")
    try:
        result = orchestrator.answer(question, context=req.context)
    except Exception as exc:
        # Log server-side; never leak internals or secrets to the client.
        print(f"[/ask error] {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=500,
                            detail={"error": "internal error answering the "
                                             "question; please try again"})
    return {
        "answer": result["answer"],
        "specialist": result["specialist"],
        "confidence": result["confidence"],
        # Structured, NUMBERED source map aligned to the answer's inline
        # [n] markers: [{"n": 1, "title": ..., "url": ...}, ...]. This
        # REPLACES the old flat URL list; normalize() also wraps any
        # legacy flat list (e.g. the faculty adapter) into the same shape.
        "sources": citations.normalize(result["sources"]),
        # Routing transparency: fused confidence plus the two signals it
        # was fused from and whether they agreed. Paths without fusion
        # (follow-ups, deterministic rules) carry nulls + "n/a".
        "confidence_detail": result.get("confidence_detail") or {
            "fused": result["confidence"], "llm_confidence": None,
            "embedding_similarity": None, "agreement": "n/a", "note": "",
        },
        "candidates": result.get("candidates", []),
        "multi_domains": result.get("multi_domains", []),
        "route_reason": result.get("route_reason", ""),
        # Ordered record of what the pipeline ACTUALLY did for this query
        # (classify / meaning-match / fuse / band / retrieve / answer ...):
        # [{"step", "detail", "data"?}, ...]. Real values, never scripted.
        "reasoning_trace": result.get("reasoning_trace") or [],
        # Faculty extras (Ayebot specialist); None/[] for other domains.
        "faculty_card": result.get("faculty_card"),
        "faculty_matches": result.get("faculty_matches", []),
        # Echo-back context: the frontend stores this per conversation and
        # resends it verbatim as `context` on the next turn.
        "context": {
            "last_specialist": result.get("last_specialist"),
            "last_ayebot_session_id": result.get("ayebot_session_id"),
            # Set on CLARIFY responses: {original_question, candidates}.
            # The next /ask can answer the clarify by naming a candidate.
            "pending_clarify": result.get("pending_clarify"),
            # The question the last specialist answered; stitched into
            # stateless-RAG follow-ups ("from when till when?").
            "last_question": result.get("last_question"),
            # Set on FAN-OUT turns: the domains that answered, so a
            # continuation re-classifies WITH the previous question.
            "last_domains": result.get("last_domains"),
        },
    }
