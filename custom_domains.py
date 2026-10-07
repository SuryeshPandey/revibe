#!/usr/bin/env python3
"""
Persistent store + registry hydration for admin-added custom domains.

An admin registers an ALREADY-BUILT knowledge source by config: a RAG
domain by Azure AI Search index name (credentials come from the shared
AZURE_SEARCH_* env — NEVER stored here), or an external service by
endpoint URL. Entries persist as JSON and are appended to domains.DOMAINS
at startup (load_into_registry) and on add, so every existing per-query
read point — router prompt, dispatch, toggles, /admin/domains — picks
them up with no further wiring. Removal is allowed for CUSTOM keys only;
the built-in domains can be disconnected (domain_state) but never removed.

SECURITY: entries hold NO secrets by design — index names, URLs and
descriptive text only. add_domain validates this shape.

Path / env var:
  CUSTOM_DOMAINS_STORE — the JSON file. Default: /home/data/
  custom_domains.json when /home/data exists (Azure App Service persistent
  disk), else ./data/custom_domains/custom_domains.json for local dev.

Entry shape:
  {key, display_name, description, examples: [..], kind: "rag"|"external",
   rag: {index_name, top_k?, system_prompt?} | None,
   external: {url, protocol: "ayebot-sse"|"json"} | None,
   added_by, added_ts}
"""

import functools
import json
import os
import re
import tempfile
import threading
import time

import domains
import rag_agent_factory

STORE_PATH = os.environ.get(
    "CUSTOM_DOMAINS_STORE",
    os.path.join("/home/data", "custom_domains.json")
    if os.path.isdir("/home/data")
    else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "data", "custom_domains", "custom_domains.json"))

# Captured BEFORE any custom entry is appended: these keys can never be
# shadowed or removed.
BUILTIN_KEYS = frozenset(d["key"] for d in domains.DOMAINS)

_KEY_RE = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")
_INDEX_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,127}$")
_PROTOCOLS = ("ayebot-sse", "json")

_lock = threading.Lock()


def _read_entries() -> list:
    try:
        with open(STORE_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


def _write_entries(entries: list):
    os.makedirs(os.path.dirname(STORE_PATH), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(STORE_PATH),
                               prefix=".custom-domains-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(entries, fh, indent=2)
        os.replace(tmp, STORE_PATH)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def validate_entry(entry: dict):
    """Return an error string for a bad entry, or None if acceptable.

    Also the security gate: only config/descriptive fields are accepted —
    there is no field a key or secret could legally travel in.
    """
    key = (entry.get("key") or "").strip().lower()
    if not _KEY_RE.match(key):
        return ("key must be 2-32 chars: lowercase letter first, then "
                "lowercase letters, digits, '-' or '_'")
    if key in BUILTIN_KEYS:
        return f"key '{key}' is a built-in domain"
    if domains.get_domain(key):
        return f"a domain with key '{key}' already exists"
    if not (entry.get("display_name") or "").strip():
        return "display_name is required"
    if len((entry.get("description") or "").strip()) < 20:
        return ("description is required (>=20 chars) — routing classifies "
                "by it, so say precisely what this domain covers")
    examples = entry.get("examples") or []
    if not (isinstance(examples, list)
            and sum(1 for e in examples if str(e).strip()) >= 2):
        return "at least 2 example questions are required (routing keys off them)"
    kind = entry.get("kind")
    if kind == "rag":
        rag = entry.get("rag") or {}
        index_name = (rag.get("index_name") or "").strip().lower()
        if not _INDEX_RE.match(index_name):
            return "rag.index_name is required (lowercase letters, digits, '-', '_')"
    elif kind == "external":
        ext = entry.get("external") or {}
        url = (ext.get("url") or "").strip()
        if not url.startswith(("https://", "http://")):
            return "external.url must be an http(s) URL"
        if ext.get("protocol") not in _PROTOCOLS:
            return f"external.protocol must be one of {_PROTOCOLS}"
    else:
        return "kind must be 'rag' or 'external'"
    return None


def _build_answer_fn(entry: dict):
    if entry["kind"] == "rag":
        rag = entry["rag"]
        return rag_agent_factory.make_rag_answer_fn(
            rag["index_name"],
            system_prompt=rag.get("system_prompt") or None,
            top_k=rag.get("top_k") or rag_agent_factory.TOP_K_DEFAULT,
            domain_label=entry["display_name"])
    ext = entry["external"]
    if ext["protocol"] == "ayebot-sse":
        import ayebot_adapter
        return functools.partial(ayebot_adapter.answer_question,
                                 url=ext["url"])
    return rag_agent_factory.make_json_answer_fn(ext["url"])


def _to_descriptor(entry: dict) -> dict:
    """Registry descriptor: the same shape as the built-in DOMAINS entries,
    plus custom/kind/index_name markers (display + admin API only)."""
    return {
        "key": entry["key"],
        "display_name": entry["display_name"],
        "description": entry["description"],
        "examples": [str(e).strip() for e in entry["examples"]
                     if str(e).strip()],
        "answer_fn": _build_answer_fn(entry),
        "custom": True,
        # Registry-facing kind matches the admin API's internal/external
        # badge vocabulary.
        "kind": "internal" if entry["kind"] == "rag" else "external",
        "index_name": (entry["rag"]["index_name"]
                       if entry["kind"] == "rag" else None),
    }


def load_into_registry():
    """Append persisted custom domains to domains.DOMAINS (idempotent).
    Called once at backend import; a broken entry is skipped with a log
    line, never allowed to take the server down."""
    with _lock:
        entries = _read_entries()
    loaded = 0
    for entry in entries:
        try:
            if domains.get_domain(entry.get("key")):
                continue  # already present (double import / reload)
            domains.DOMAINS.append(_to_descriptor(entry))
            loaded += 1
        except Exception as exc:
            print(f"[custom_domains] skipped bad entry "
                  f"{entry.get('key')!r}: {type(exc).__name__}: {exc}",
                  flush=True)
    if loaded:
        print(f"[custom_domains] loaded {loaded} custom domain(s) "
              f"from {STORE_PATH}", flush=True)


def add_domain(entry: dict, added_by: str = None) -> dict:
    """Validate, persist and register one custom domain. Raises ValueError
    with a human-readable message on bad input."""
    error = validate_entry(entry)
    if error:
        raise ValueError(error)
    stored = {
        "key": entry["key"].strip().lower(),
        "display_name": entry["display_name"].strip(),
        "description": entry["description"].strip(),
        "examples": [str(e).strip() for e in (entry.get("examples") or [])
                     if str(e).strip()],
        "kind": entry["kind"],
        "rag": ({"index_name": entry["rag"]["index_name"].strip().lower(),
                 **({"top_k": int(entry["rag"]["top_k"])}
                    if entry.get("rag", {}).get("top_k") else {}),
                 **({"system_prompt": entry["rag"]["system_prompt"].strip()}
                    if entry.get("rag", {}).get("system_prompt") else {})}
                if entry["kind"] == "rag" else None),
        "external": ({"url": entry["external"]["url"].strip(),
                      "protocol": entry["external"]["protocol"]}
                     if entry["kind"] == "external" else None),
        "added_by": added_by,
        "added_ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    descriptor = _to_descriptor(stored)  # build first: fails before persist
    with _lock:
        entries = _read_entries()
        if any(e.get("key") == stored["key"] for e in entries):
            raise ValueError(f"a domain with key '{stored['key']}' "
                             "already exists")
        entries.append(stored)
        _write_entries(entries)
        domains.DOMAINS.append(descriptor)
    return stored


def remove_domain(key: str):
    """Remove a CUSTOM domain from the JSON and the live registry.
    Raises KeyError for an unknown custom key, ValueError for a built-in."""
    key = (key or "").strip().lower()
    if key in BUILTIN_KEYS:
        raise ValueError(f"'{key}' is a built-in domain — it can be "
                         "disconnected but not removed")
    with _lock:
        entries = _read_entries()
        remaining = [e for e in entries if e.get("key") != key]
        in_registry = domains.get_domain(key) is not None
        if len(remaining) == len(entries) and not in_registry:
            raise KeyError(f"no custom domain with key '{key}'")
        _write_entries(remaining)
        domains.DOMAINS[:] = [d for d in domains.DOMAINS
                              if d["key"] != key]
