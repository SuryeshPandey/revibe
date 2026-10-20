#!/usr/bin/env python3
"""
Build the LOCAL (Chroma + BM25) search index from the backed-up exports.

Source of truth: backups/search/<domain>-index-docs.json — the exact chunks
that served production (content / title / source_url / doc_type), exported
from Azure AI Search before teardown and committed to git. Azure never
returned the stored vectors (content_vector is non-retrievable), so this
script re-embeds every chunk with the ACTIVE provider's embedding model
(llm_provider: ollama / openai / azure) and writes:

  data/local_index/<domain>-index/chunks.jsonl   chunk text + metadata (BM25)
  data/local_index/<domain>-index/meta.json      embed model, dim, count
  data/local_index/chroma/                       Chroma collection per index

Usage:
  python build_local_index.py                    # every export found
  python build_local_index.py --domain admission [--fresh]

--fresh deletes the existing Chroma collection first. Re-running without it
also fully rewrites the collection (ids are stable), so --fresh only matters
after changing the embedding model/provider.
"""

import argparse
import glob
import json
import os
import sys
import time

import llm_provider
from search_backend import LOCAL_INDEX_DIR

BACKUP_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "backups", "search")
EMBED_BATCH = 16


def _available_domains():
    pattern = os.path.join(BACKUP_DIR, "*-index-docs.json")
    return sorted(os.path.basename(p)[: -len("-index-docs.json")]
                  for p in glob.glob(pattern))


def _embed_batch(texts):
    client = llm_provider.client()
    model = llm_provider.embed_model()
    try:
        res = client.embeddings.create(model=model, input=texts)
        return [d.embedding for d in sorted(res.data, key=lambda d: d.index)]
    except Exception:
        # Some Ollama builds reject list inputs — fall back to one-by-one.
        return [client.embeddings.create(model=model, input=t).data[0].embedding
                for t in texts]


def build(domain: str, fresh: bool = False) -> dict:
    index_name = f"{domain}-index"
    docs_path = os.path.join(BACKUP_DIR, f"{index_name}-docs.json")
    with open(docs_path, encoding="utf-8") as fh:
        docs = json.load(fh)
    print(f"[{index_name}] {len(docs)} chunks from "
          f"{os.path.relpath(docs_path)}")

    import chromadb
    chroma = chromadb.PersistentClient(
        path=os.path.join(LOCAL_INDEX_DIR, "chroma"))
    if fresh:
        try:
            chroma.delete_collection(index_name)
            print(f"[{index_name}] dropped existing collection (--fresh)")
        except Exception:
            pass
    collection = chroma.get_or_create_collection(
        index_name, metadata={"hnsw:space": "cosine"})

    dim = None
    t0 = time.time()
    for start in range(0, len(docs), EMBED_BATCH):
        batch = docs[start:start + EMBED_BATCH]
        vectors = _embed_batch([d["content"] for d in batch])
        dim = len(vectors[0])
        collection.upsert(
            ids=[d["id"] for d in batch],
            embeddings=vectors,
            # Chroma requires non-empty documents; metadata stays in chunks.jsonl
            documents=[d["content"][:100] for d in batch],
        )
        done = min(start + EMBED_BATCH, len(docs))
        print(f"\r[{index_name}] embedded {done}/{len(docs)}",
              end="", flush=True)
    print(f"  ({time.time() - t0:.0f}s)")

    index_dir = os.path.join(LOCAL_INDEX_DIR, index_name)
    os.makedirs(index_dir, exist_ok=True)
    with open(os.path.join(index_dir, "chunks.jsonl"), "w",
              encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps({
                "id": d["id"], "content": d["content"],
                "title": d.get("title"), "source_url": d.get("source_url"),
                "doc_type": d.get("doc_type"), "domain": d.get("domain"),
            }) + "\n")
    meta = {
        "provider": llm_provider.provider(),
        "embed_model": llm_provider.embed_model(),
        "dim": dim,
        "count": len(docs),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(os.path.join(index_dir, "meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", help="one domain (default: all exports)")
    parser.add_argument("--fresh", action="store_true",
                        help="drop the Chroma collection before rebuilding")
    args = parser.parse_args()

    llm_provider.check_or_exit()
    print(f"provider={llm_provider.provider()} "
          f"embed_model={llm_provider.embed_model()}")

    domains = [args.domain] if args.domain else _available_domains()
    if not domains:
        print(f"ERROR: no exports in {BACKUP_DIR}", file=sys.stderr)
        return 1
    for domain in domains:
        meta = build(domain, fresh=args.fresh)
        print(f"[{domain}-index] done: {meta['count']} chunks, "
              f"dim {meta['dim']} ({meta['embed_model']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
