#!/usr/bin/env python3
"""
Feedback store + few-shot example memory for the Revibe orchestrator.

Every /feedback rating is appended to a local JSONL file (real, persistent,
survives restarts). Ratings that CONFIRM a domain — a thumbs-up on a routed
answer, or a thumbs-down that names the corrected domain — also become
"confirmed examples" {question, embedding, domain} kept in memory. The
orchestrator consults them at classify time: a new question whose embedding
is close enough to a confirmed example gets that example's domain as an
extra routing signal (see orchestrator._apply_feedback_learning).

Honesty guarantees: with an empty store best_match() returns None and the
orchestrator's "Learned from feedback" trace step says applied:false — the
learning path is inert until real feedback exists. One confirmed example
per normalized question (latest rating wins), so a correction supersedes an
earlier thumbs-up on the same question.
"""

import json
import math
import os
import threading
import time

# JSONL lives next to the other data; override with FEEDBACK_STORE for tests.
STORE_PATH = os.environ.get(
    "FEEDBACK_STORE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "data", "feedback", "feedback.jsonl"))

_lock = threading.Lock()
_confirmed = None  # {normalized question: {"question", "domain", "embedding"}}


def _norm(question: str) -> str:
    return " ".join((question or "").lower().split())


def _confirmed_domain(entry: dict):
    """The domain this feedback record CONFIRMS, or None.

    Thumbs-up confirms the routed domain; thumbs-down confirms only the
    user's explicit correction. A plain thumbs-down is logged but teaches
    nothing (we know the route was wrong, not what was right).
    """
    if entry.get("rating") == "up":
        return entry.get("routed_domain")
    if entry.get("rating") == "down":
        return entry.get("corrected_domain") or None
    return None


def _ingest(entry: dict):
    """Fold one record into the in-memory confirmed-example map."""
    domain = _confirmed_domain(entry)
    if not domain or not entry.get("embedding"):
        return
    _confirmed[_norm(entry["question"])] = {
        "question": entry["question"],
        "domain": domain,
        "embedding": entry["embedding"],
    }


def _load():
    global _confirmed
    if _confirmed is not None:
        return
    _confirmed = {}
    try:
        with open(STORE_PATH, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    _ingest(json.loads(line))
                except (json.JSONDecodeError, TypeError, KeyError):
                    continue  # one bad line never poisons the store
    except FileNotFoundError:
        pass


def record(question: str, routed_domain: str, fused_confidence,
           rating: str, corrected_domain=None, embedding=None,
           source=None, username=None) -> dict:
    """Persist one feedback record; returns {stored, confirmed_domain}.

    Appends to the JSONL and, when the record confirms a domain AND has an
    embedding, makes it immediately available to best_match() — learning
    works from the very next question, no restart needed.

    `source` is an audit tag only ("admin" for admin queue assignments;
    None for student thumbs). It is stored with the record but deliberately
    ignored by ingest/matching — an admin example carries exactly the same
    weight as a thumbs one.

    `username` is likewise an audit/accountability tag only (the logged-in
    account that sent the rating). Stored with the record, ignored by
    ingest/matching — it never changes what a rating teaches.
    """
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "question": question,
        "routed_domain": routed_domain,
        "fused_confidence": fused_confidence,
        "rating": rating,
        "corrected_domain": corrected_domain,
        "embedding": embedding,
        "source": source,
        "username": username,
    }
    with _lock:
        _load()
        os.makedirs(os.path.dirname(STORE_PATH), exist_ok=True)
        with open(STORE_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        _ingest(entry)
    return {"stored": True, "confirmed_domain": _confirmed_domain(entry)}


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def best_match(q_emb):
    """Most similar confirmed example to this question embedding, or None.

    Returns {"question", "domain", "similarity"} for the single best match
    across ALL confirmed examples (no threshold here — the orchestrator
    applies its own and reports the nearest miss honestly).
    """
    if not q_emb:
        return None
    with _lock:
        _load()
        examples = list(_confirmed.values())
    best = None
    for ex in examples:
        # Examples embedded with a different model (e.g. Azure-era 1536-dim
        # vs local nomic 768-dim) are incomparable — skip, never fake a sim.
        if len(ex["embedding"]) != len(q_emb):
            continue
        sim = _cosine(q_emb, ex["embedding"])
        if best is None or sim > best["similarity"]:
            best = {"question": ex["question"], "domain": ex["domain"],
                    "similarity": sim}
    return best


def count_for_user_today(username: str) -> int:
    """How many feedback records this user submitted today (local time) —
    used by the /feedback endpoint's per-user daily rate limit (same
    pattern as escalation_store.count_for_user_today). Reads the raw
    JSONL: the in-memory map only keeps confirmed examples."""
    today = time.strftime("%Y-%m-%d")
    count = 0
    with _lock:
        try:
            with open(STORE_PATH, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(entry, dict):
                        continue
                    if entry.get("username") == username and \
                            (entry.get("ts") or "").startswith(today):
                        count += 1
        except FileNotFoundError:
            pass
    return count


def confirmed_count() -> int:
    with _lock:
        _load()
        return len(_confirmed)
