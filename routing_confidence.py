#!/usr/bin/env python3
"""
Embedding-similarity routing signal for the Revibe orchestrator.

Each registry domain gets a "domain embedding" (its description + examples,
embedded once with text-embedding-3-small and cached in memory). A question
is embedded once and compared (cosine) against every domain, giving an
LLM-independent view of where it belongs. The orchestrator fuses this with
the LLM router's self-reported confidence.
"""

import math

import domain_state
from domains import DOMAINS

_domain_embeddings = None  # key -> vector, built on first use


def _embed(client, deployment: str, text: str):
    return client.embeddings.create(model=deployment, input=text).data[0].embedding


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def question_embedding(question: str, client, deployment: str):
    """Embed one question (used by the feedback few-shot memory too)."""
    return _embed(client, deployment, question)


def domain_similarities(question: str, client, deployment: str,
                        q_emb=None) -> dict:
    """Cosine similarity of the question to every domain, {key: sim}.

    Pass q_emb to reuse an already-computed question embedding (one API
    call per question even when the caller also needs the raw vector).
    Raises the openai SDK's errors on API failure; callers decide fallback.
    """
    global _domain_embeddings
    if _domain_embeddings is None:
        _domain_embeddings = {}
    # Lazy PER-KEY: any registry domain missing from the cache (e.g. one
    # added at runtime after the first query) is embedded on demand, so a
    # late-added domain can never KeyError the fusion path.
    for d in DOMAINS:
        if d["key"] not in _domain_embeddings:
            profile = (f"{d['display_name']}. {d['description']} "
                       "Example questions: " + " | ".join(d["examples"]))
            _domain_embeddings[d["key"]] = _embed(client, deployment, profile)
    if q_emb is None:
        q_emb = _embed(client, deployment, question)
    return {key: _cosine(q_emb, emb)
            for key, emb in _domain_embeddings.items()
            if domain_state.is_enabled(key)}
