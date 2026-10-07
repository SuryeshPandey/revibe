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
import feedback_store
import orchestrator
import routing_confidence
from domains import get_domain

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


class FeedbackRequest(BaseModel):
    question: str
    routed_domain: str
    fused_confidence: Optional[float] = None
    rating: str                       # "up" | "down"
    corrected_domain: Optional[str] = None


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    """Record a thumbs rating; confirmed routes become few-shot examples.

    A thumbs-up on a real domain (or a thumbs-down naming the corrected
    domain) is stored WITH the question's embedding so the orchestrator can
    match future similar questions against it. Every rating is appended to
    the persistent JSONL either way — nothing is faked or dropped.
    """
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=422, detail="question is empty")
    if req.rating not in ("up", "down"):
        raise HTTPException(status_code=422, detail="rating must be up|down")
    corrected = (req.corrected_domain or "").strip().lower() or None
    if corrected and not get_domain(corrected):
        raise HTTPException(status_code=422, detail="unknown corrected_domain")
    routed = (req.routed_domain or "").strip().lower()

    # Only a rating that CONFIRMS a real registry domain needs an embedding
    # (that's what makes it a reusable few-shot example). The embedding is
    # computed server-side; a transient embedding failure still records the
    # rating, just without learnability.
    confirms = corrected if req.rating == "down" else (
        routed if get_domain(routed) else None)
    embedding = None
    if confirms:
        try:
            embedding = routing_confidence.question_embedding(
                question, orchestrator._openai(),
                orchestrator._load_env()["AZURE_OPENAI_EMBED_DEPLOYMENT"])
        except Exception as exc:
            print(f"[/feedback embedding error] {type(exc).__name__}: {exc}",
                  flush=True)
    try:
        outcome = feedback_store.record(
            question=question,
            routed_domain=routed,
            fused_confidence=req.fused_confidence,
            rating=req.rating,
            corrected_domain=corrected,
            embedding=embedding,
        )
    except Exception as exc:
        print(f"[/feedback error] {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=500,
                            detail={"error": "could not record feedback"})
    return {
        "status": "recorded",
        # The domain this rating confirmed as a few-shot example (null when
        # it taught nothing, e.g. a thumbs-down without a correction).
        "learned_domain": (outcome["confirmed_domain"]
                           if embedding is not None else None),
        "confirmed_examples_stored": feedback_store.confirmed_count(),
    }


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
