#!/usr/bin/env python3
"""
Switchable hybrid retrieval for Revibe: SEARCH_BACKEND = azure | local.

Unset, it defaults to "azure" when AZURE_SEARCH_ENDPOINT is configured and
"local" otherwise (same convention as llm_provider).

  azure -> the original Azure AI Search hybrid call (BM25 keyword + HNSW
           vector in one request).
  local -> Chroma (vector, cosine) + rank_bm25 (keyword) over the same
           chunks, fused with reciprocal-rank fusion — the closest local
           equivalent of Azure's hybrid ranking. Chunks + vectors live in
           data/local_index/ (built by build_local_index.py); nothing
           leaves the machine.

Both paths return plain dicts with the standard ingestion-schema fields
(content / source_url / title / doc_type), so every agent is backend-blind.
"""

import json
import os
import re
import sys
import threading

from dotenv import load_dotenv

SELECT_FIELDS = ["content", "source_url", "title", "doc_type"]
RRF_K = 60  # standard reciprocal-rank-fusion constant

LOCAL_INDEX_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "local_index")

_backend = None
_lock = threading.Lock()
_azure_clients = {}   # index_name -> SearchClient
_local_indexes = {}   # index_name -> _LocalIndex


def backend() -> str:
    global _backend
    if _backend is None:
        load_dotenv()
        b = (os.environ.get("SEARCH_BACKEND") or "").lower().strip()
        if not b:
            b = "azure" if os.environ.get("AZURE_SEARCH_ENDPOINT") else "local"
        if b not in ("azure", "local"):
            raise RuntimeError(
                f"SEARCH_BACKEND={b!r} — must be azure or local")
        _backend = b
    return _backend


# --------------------------------------------------------------------------- #
# Azure path (original behavior, verbatim semantics)                           #
# --------------------------------------------------------------------------- #

def _azure_client(index_name: str):
    with _lock:
        if index_name not in _azure_clients:
            from azure.core.credentials import AzureKeyCredential
            from azure.search.documents import SearchClient
            endpoint = os.environ.get("AZURE_SEARCH_ENDPOINT")
            key = os.environ.get("AZURE_SEARCH_ADMIN_KEY")
            if not endpoint or not key:
                raise RuntimeError(
                    "SEARCH_BACKEND=azure needs AZURE_SEARCH_ENDPOINT "
                    "and AZURE_SEARCH_ADMIN_KEY")
            _azure_clients[index_name] = SearchClient(
                endpoint=endpoint, index_name=index_name,
                credential=AzureKeyCredential(key))
        return _azure_clients[index_name]


def _azure_search(index_name, question, embedding, top_k):
    from azure.search.documents.models import VectorizedQuery
    vector_query = VectorizedQuery(
        vector=embedding, k_nearest_neighbors=top_k, fields="content_vector")
    results = _azure_client(index_name).search(
        search_text=question,
        vector_queries=[vector_query],
        select=SELECT_FIELDS,
        top=top_k,
    )
    return [{f: r.get(f) for f in SELECT_FIELDS} for r in list(results)[:top_k]]


# --------------------------------------------------------------------------- #
# Local path (Chroma vector + rank_bm25 keyword, RRF-fused)                     #
# --------------------------------------------------------------------------- #

def _tokenize(text: str):
    return re.findall(r"\w+", (text or "").lower())


class _LocalIndex:
    """One domain's chunks: BM25 in memory + a Chroma collection on disk."""

    def __init__(self, index_name: str):
        self.index_name = index_name
        index_dir = os.path.join(LOCAL_INDEX_DIR, index_name)
        chunks_path = os.path.join(index_dir, "chunks.jsonl")
        if not os.path.exists(chunks_path):
            raise RuntimeError(
                f"local index {index_name!r} not built — run "
                f"`python build_local_index.py --domain "
                f"{index_name.removesuffix('-index')}` first")
        self.chunks = []
        with open(chunks_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    self.chunks.append(json.loads(line))
        self.by_id = {c["id"]: c for c in self.chunks}

        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([_tokenize(c["content"]) for c in self.chunks])

        import chromadb
        chroma = chromadb.PersistentClient(
            path=os.path.join(LOCAL_INDEX_DIR, "chroma"))
        self.collection = chroma.get_collection(index_name)

        meta_path = os.path.join(index_dir, "meta.json")
        self.meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as fh:
                self.meta = json.load(fh)

    def search(self, question, embedding, top_k):
        n = min(max(top_k * 3, 10), len(self.chunks))

        built_dim = self.meta.get("dim")
        if built_dim and embedding is not None and len(embedding) != built_dim:
            raise RuntimeError(
                f"embedding dim {len(embedding)} != index dim {built_dim} "
                f"({self.meta.get('embed_model')}) — rebuild the local "
                "index with the active provider (build_local_index.py)")

        vec_rank = {}
        if embedding is not None:
            res = self.collection.query(
                query_embeddings=[embedding], n_results=n, include=[])
            for rank, cid in enumerate(res["ids"][0]):
                vec_rank[cid] = rank

        scores = self.bm25.get_scores(_tokenize(question))
        bm25_order = sorted(range(len(self.chunks)),
                            key=lambda i: scores[i], reverse=True)[:n]
        bm25_rank = {self.chunks[i]["id"]: r
                     for r, i in enumerate(bm25_order) if scores[i] > 0}

        fused = {}
        for cid, r in vec_rank.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r + 1)
        for cid, r in bm25_rank.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r + 1)

        top = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [{f: self.by_id[cid].get(f) for f in SELECT_FIELDS}
                for cid in top]


def _local_index(index_name: str) -> "_LocalIndex":
    with _lock:
        if index_name not in _local_indexes:
            _local_indexes[index_name] = _LocalIndex(index_name)
        return _local_indexes[index_name]


def invalidate_local(index_name: str = None):
    """Drop cached local index(es) after a rebuild."""
    with _lock:
        if index_name is None:
            _local_indexes.clear()
        else:
            _local_indexes.pop(index_name, None)


# --------------------------------------------------------------------------- #
# Public API                                                                    #
# --------------------------------------------------------------------------- #

def search(index_name: str, question: str, embedding, top_k: int):
    """Hybrid search, backend-blind. Returns up to top_k dicts with
    content / source_url / title / doc_type. Raises on infrastructure
    errors; callers keep their existing graceful-decline handling."""
    if backend() == "azure":
        return _azure_search(index_name, question, embedding, top_k)
    return _local_index(index_name).search(question, embedding, top_k)
