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
import domain_state
import feedback_store
import orchestrator
import routing_confidence
from domains import DOMAINS, get_domain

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


# The /feedback endpoint now requires a login (poisoning defense) and is
# declared BELOW the auth section — Depends(get_current_user) needs the
# dependency to exist when the route is registered.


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


# --------------------------------------------------------------------------- #
# AUTH (additive) — accounts + session tokens; see auth_store.py.              #
# Env vars: AUTH_STORE (accounts file), AUTH_JWT_SECRET (token signing),       #
# ADMIN_USER / ADMIN_PASS (one-time admin seeding at startup).                 #
# --------------------------------------------------------------------------- #

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

import auth_store

_bearer = HTTPBearer(auto_error=False)


@app.on_event("startup")
def _seed_admin_account():
    auth_store.seed_admin()  # logs + skips when ADMIN_USER/ADMIN_PASS unset


class CredentialsRequest(BaseModel):
    username: str
    password: str


def get_current_user(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> dict:
    """Resolve `Authorization: Bearer <token>` to {username, role} or 401."""
    identity = auth_store.verify_token(creds.credentials) if creds else None
    if not identity:
        raise HTTPException(status_code=401,
                            detail="missing or invalid token",
                            headers={"WWW-Authenticate": "Bearer"})
    return identity


def require_admin(user: dict = Depends(get_current_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="admin role required")
    return user


@app.post("/auth/register", status_code=201)
def auth_register(req: CredentialsRequest):
    """Create a 'user' account. Admins exist only via ADMIN_USER seeding."""
    try:
        user = auth_store.create_user(req.username, req.password, role="user")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"status": "registered",
            "username": user["username"], "role": user["role"]}


@app.post("/auth/login")
def auth_login(req: CredentialsRequest):
    user = auth_store.verify_user(req.username, req.password)
    if not user:
        raise HTTPException(status_code=401,
                            detail="invalid username or password")
    session = auth_store.issue_token(user["username"], user["role"])
    return {**session, "username": user["username"], "role": user["role"]}


@app.get("/auth/me")
def auth_me(user: dict = Depends(get_current_user)):
    """Token-protected test endpoint: who am I?"""
    return user


# --------------------------------------------------------------------------- #
# FEEDBACK — now login-gated (poisoning defense). Feedback influences          #
# routing, so each rating must come from an accountable logged-in user:       #
# 401 without a valid Bearer token, username recorded on the record (audit    #
# tag only — ignored by learning/matching), and the same 10-per-day-per-user  #
# cap as /escalate. What a rating stores and teaches is otherwise unchanged.  #
# --------------------------------------------------------------------------- #

FEEDBACK_PER_DAY = 10


@app.post("/feedback")
def feedback(req: FeedbackRequest, user: dict = Depends(get_current_user)):
    """Record a thumbs rating; confirmed routes become few-shot examples.

    Requires login. A thumbs-up on a real domain (or a thumbs-down naming
    the corrected domain) is stored WITH the question's embedding so the
    orchestrator can match future similar questions against it. Every
    rating is appended to the persistent JSONL either way — nothing is
    faked or dropped.
    """
    if feedback_store.count_for_user_today(user["username"]) >= \
            FEEDBACK_PER_DAY:
        raise HTTPException(
            status_code=429,
            detail=f"Daily feedback limit reached "
                   f"({FEEDBACK_PER_DAY} per day) — please try again "
                   f"tomorrow.")
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=422, detail="question is empty")
    if req.rating not in ("up", "down"):
        raise HTTPException(status_code=422, detail="rating must be up|down")
    corrected = (req.corrected_domain or "").strip().lower() or None
    if corrected and not get_domain(corrected):
        raise HTTPException(status_code=422, detail="unknown corrected_domain")
    if corrected and not domain_state.is_enabled(corrected):
        # A disconnected domain can't be taught toward: the correction
        # would store a confirmed example routing couldn't honor.
        raise HTTPException(status_code=422,
                            detail="corrected_domain is currently disabled")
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
            username=user["username"],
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


# --------------------------------------------------------------------------- #
# ESCALATION (additive) — logged-in users file dead-end queries for review.    #
# Writes to escalation_store only; /ask, routing and scoring are untouched.    #
# --------------------------------------------------------------------------- #

import escalation_store

ESCALATIONS_PER_DAY = 10


class EscalateRequest(BaseModel):
    question: str
    routed_domain_or_null: Optional[str] = None
    fused_confidence: Optional[float] = None


@app.post("/escalate", status_code=201)
def escalate(req: EscalateRequest, user: dict = Depends(get_current_user)):
    """Queue a query the bot couldn't resolve (requires login)."""
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=422, detail="question is empty")
    if escalation_store.count_for_user_today(user["username"]) >= \
            ESCALATIONS_PER_DAY:
        raise HTTPException(
            status_code=429,
            detail=f"Daily escalation limit reached "
                   f"({ESCALATIONS_PER_DAY} per day) — please try again "
                   f"tomorrow.")
    try:
        record = escalation_store.add_escalation(
            question=question,
            routed_domain_or_null=req.routed_domain_or_null,
            fused_confidence=req.fused_confidence,
            escalated_by=user["username"])
    except Exception as exc:
        print(f"[/escalate error] {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=500,
                            detail={"error": "could not record escalation"})
    return {"status": "escalated", "id": record["id"]}


# --------------------------------------------------------------------------- #
# ADMIN REVIEW QUEUE (additive) — admins see escalations and assign the        #
# correct domain. The assignment writes a confirmed example through the SAME   #
# feedback_store.record path a thumbs-down-with-correction uses (tagged        #
# source="admin" for audit) — routing, boosts and thresholds are untouched.    #
# --------------------------------------------------------------------------- #

@app.get("/admin/escalations")
def admin_escalations(status: Optional[str] = None,
                      admin: dict = Depends(require_admin)):
    """The escalation queue; ?status=open|resolved filters it."""
    try:
        records = escalation_store.list_escalations(status_filter=status)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"escalations": records}


class ResolveRequest(BaseModel):
    assigned_domain: str


@app.post("/admin/escalations/{esc_id}/resolve")
def admin_resolve(esc_id: str, req: ResolveRequest,
                  admin: dict = Depends(require_admin)):
    assigned = (req.assigned_domain or "").strip().lower()
    if not get_domain(assigned):
        raise HTTPException(status_code=422, detail="unknown assigned_domain")
    try:
        record = escalation_store.resolve_escalation(
            esc_id, assigned, admin["username"])
    except KeyError:
        raise HTTPException(status_code=404, detail="escalation not found")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    # Confirmed example via the EXISTING feedback path — identical mechanism
    # to a student thumbs-down naming the corrected domain. An embedding
    # failure still records the assignment, just without learnability
    # (mirrors /feedback's behavior).
    embedding = None
    try:
        embedding = routing_confidence.question_embedding(
            record["question"], orchestrator._openai(),
            orchestrator._load_env()["AZURE_OPENAI_EMBED_DEPLOYMENT"])
    except Exception as exc:
        print(f"[/admin/resolve embedding error] {type(exc).__name__}: {exc}",
              flush=True)
    try:
        feedback_store.record(
            question=record["question"],
            routed_domain=record.get("routed_domain_or_null") or "",
            fused_confidence=record.get("fused_confidence"),
            rating="down",
            corrected_domain=assigned,
            embedding=embedding,
            source="admin",
        )
    except Exception as exc:
        print(f"[/admin/resolve feedback error] {type(exc).__name__}: {exc}",
              flush=True)
        raise HTTPException(
            status_code=500,
            detail={"error": "escalation resolved but the confirmed "
                             "example could not be written"})
    return {
        "escalation": record,
        # Null when the embedding failed: the assignment is logged but
        # taught nothing (same honesty rule as /feedback).
        "learned_domain": assigned if embedding is not None else None,
        "confirmed_examples_stored": feedback_store.confirmed_count(),
    }


# --------------------------------------------------------------------------- #
# ADMIN DOMAIN TOGGLES (additive) — connect/disconnect a domain at runtime.    #
# Writes only domain_state's JSON; the orchestrator reads enabled-state per    #
# query, so a toggle takes effect on the next /ask with NO restart. Routing    #
# math, thresholds and fusion are untouched — a disabled domain simply         #
# becomes invisible to every routing read point.                               #
# --------------------------------------------------------------------------- #

import sys as _sys


def _domain_kind(d: dict) -> str:
    """'internal' for RAG specialists (their module has an Azure Search
    INDEX_NAME), 'external' for adapter-backed domains (e.g. Ayebot).
    Custom (factory-built) domains carry their kind on the descriptor."""
    if d.get("kind"):
        return d["kind"]
    mod = _sys.modules.get(d["answer_fn"].__module__)
    return "internal" if getattr(mod, "INDEX_NAME", None) else "external"


@app.get("/admin/domains")
def admin_domains(admin: dict = Depends(require_admin)):
    """Every registry domain with its live enabled state and kind."""
    return {"domains": [
        {
            "key": d["key"],
            "display_name": d["display_name"],
            "enabled": domain_state.is_enabled(d["key"]),
            "kind": _domain_kind(d),
            # Custom domains can be removed; built-ins only disconnected.
            "custom": bool(d.get("custom")),
        }
        for d in DOMAINS
    ]}


# Custom domains (admin-added, connect-by-config): hydrate persisted
# entries into the live registry at import so routing sees them from the
# first query after a restart. NO secrets live in this store — RAG domains
# reuse the shared AZURE_SEARCH_* env, external ones hold only a URL.
import custom_domains

custom_domains.load_into_registry()


class AddDomainRequest(BaseModel):
    kind: str                      # "rag" | "external"
    key: str
    display_name: str
    description: str
    examples: Optional[list] = None
    rag: Optional[dict] = None      # {index_name, top_k?, system_prompt?}
    external: Optional[dict] = None  # {url, protocol: "ayebot-sse"|"json"}


@app.post("/admin/domains/add", status_code=201)
def admin_add_domain(req: AddDomainRequest,
                     admin: dict = Depends(require_admin)):
    """Register an already-built index / external endpoint as a domain.

    Connect-by-config only: the request carries NO credentials, and none
    are persisted. A built-in key (previously removed) is RESTORED from
    its original configuration — same index, prompt and top_k, identical
    behavior; the supplied connection details must match the originals.
    The domain is live for routing immediately and starts connected.
    """
    try:
        stored = custom_domains.add_domain(
            {
                "kind": req.kind,
                "key": (req.key or "").strip().lower(),
                "display_name": req.display_name,
                "description": req.description,
                "examples": req.examples or [],
                "rag": req.rag,
                "external": req.external,
            },
            added_by=admin["username"])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        print(f"[/admin/domains/add error] {type(exc).__name__}: {exc}",
              flush=True)
        raise HTTPException(status_code=500,
                            detail={"error": "could not add the domain"})
    d = get_domain(stored["key"])
    # A just-added or just-restored domain starts CONNECTED regardless of
    # any stale toggle state left from before its removal.
    domain_state.set_enabled(d["key"], True)
    print(f"[domain add] {d['key']} "
          f"({'restored built-in' if stored.get('restored_builtin') else 'custom'}) "
          f"by {admin['username']}", flush=True)
    return {"domain": {
        "key": d["key"],
        "display_name": d["display_name"],
        "enabled": domain_state.is_enabled(d["key"]),
        "kind": _domain_kind(d),
        "custom": bool(d.get("custom")),
    }}


@app.get("/admin/domains/catalog")
def admin_domains_catalog(admin: dict = Depends(require_admin)):
    """Removed built-ins with their canonical pre-fill details, so the
    Add form can restore one without the admin retyping anything. The
    connection details are derived from the agent code — never secrets."""
    return {"removed_builtins": custom_domains.removed_builtin_catalog()}


@app.delete("/admin/domains/{key}")
def admin_remove_domain(key: str, admin: dict = Depends(require_admin)):
    """Remove ANY domain entirely (effective on the next query, no
    restart). A built-in's original configuration is retained server-side
    so it can be re-added exactly as it was."""
    key = (key or "").strip().lower()
    try:
        custom_domains.remove_domain(key)
    except KeyError:
        raise HTTPException(status_code=404, detail="unknown domain")
    # Drop its cached profile embedding so the similarity signal can't
    # keep scoring a domain that no longer exists.
    if routing_confidence._domain_embeddings:
        routing_confidence._domain_embeddings.pop(key, None)
    print(f"[domain remove] {key} by {admin['username']}", flush=True)
    return {"removed": key,
            "builtin": key in custom_domains.BUILTIN_KEYS}


class DomainToggleRequest(BaseModel):
    enabled: bool


@app.post("/admin/domains/{key}/toggle")
def admin_toggle_domain(key: str, req: DomainToggleRequest,
                        admin: dict = Depends(require_admin)):
    key = (key or "").strip().lower()
    if not get_domain(key):
        raise HTTPException(status_code=404, detail="unknown domain")
    try:
        domain_state.set_enabled(key, req.enabled)
    except Exception as exc:
        print(f"[/admin/domains toggle error] {type(exc).__name__}: {exc}",
              flush=True)
        raise HTTPException(status_code=500,
                            detail={"error": "could not persist the toggle"})
    print(f"[domain toggle] {key} -> "
          f"{'enabled' if req.enabled else 'disabled'} "
          f"by {admin['username']}", flush=True)
    return {"key": key, "enabled": domain_state.is_enabled(key)}
