#!/usr/bin/env python3
"""
Switchable chat + embeddings provider for Revibe: azure | openai | ollama.

LLM_PROVIDER in .env picks the backend. Unset, it defaults to "azure" when
AZURE_OPENAI_ENDPOINT is configured (the original cloud setup) and "ollama"
otherwise, so a laptop with no Azure vars at all runs fully local with zero
extra config.

Every call site keeps using the OpenAI SDK surface (chat.completions.create /
embeddings.create); only the client construction and model names differ:

  azure  -> AzureOpenAI + AZURE_OPENAI_* deployments
  openai -> api.openai.com + OPENAI_API_KEY (pay-per-use, no standing bill)
  ollama -> local Ollama server's OpenAI-compatible API (free, offline)

compat_env() returns the legacy AZURE_OPENAI_*-keyed dict so existing
callers of orchestrator._load_env()[...] keep working unchanged whatever
the provider. Secrets are read from env only, never stored or printed.
"""

import os
import sys

from dotenv import load_dotenv

OPENAI_API_VERSION = "2024-10-21"

_DEFAULTS = {
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "chat": "qwen2.5:7b",
        "embed": "nomic-embed-text",
    },
    "openai": {
        "chat": "gpt-4.1-mini",
        "embed": "text-embedding-3-small",
    },
}

_provider = None
_client = None


def provider() -> str:
    """Active provider name: azure | openai | ollama."""
    global _provider
    if _provider is None:
        load_dotenv()
        p = (os.environ.get("LLM_PROVIDER") or "").lower().strip()
        if not p:
            p = "azure" if os.environ.get("AZURE_OPENAI_ENDPOINT") else "ollama"
        if p not in ("azure", "openai", "ollama"):
            raise RuntimeError(
                f"LLM_PROVIDER={p!r} — must be azure, openai or ollama")
        _provider = p
    return _provider


def _require(*names: str) -> dict:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise RuntimeError(
            f"LLM_PROVIDER={provider()} needs env var(s): "
            + ", ".join(missing))
    return {n: os.environ[n] for n in names}


def chat_model() -> str:
    p = provider()
    if p == "azure":
        return _require("AZURE_OPENAI_CHAT_DEPLOYMENT")[
            "AZURE_OPENAI_CHAT_DEPLOYMENT"]
    if p == "openai":
        return os.environ.get("OPENAI_CHAT_MODEL") or _DEFAULTS["openai"]["chat"]
    return os.environ.get("OLLAMA_CHAT_MODEL") or _DEFAULTS["ollama"]["chat"]


def embed_model() -> str:
    p = provider()
    if p == "azure":
        return _require("AZURE_OPENAI_EMBED_DEPLOYMENT")[
            "AZURE_OPENAI_EMBED_DEPLOYMENT"]
    if p == "openai":
        return os.environ.get("OPENAI_EMBED_MODEL") or _DEFAULTS["openai"]["embed"]
    return os.environ.get("OLLAMA_EMBED_MODEL") or _DEFAULTS["ollama"]["embed"]


def client():
    """One lazily-built OpenAI-SDK client for the active provider."""
    global _client
    if _client is not None:
        return _client
    p = provider()
    if p == "azure":
        from openai import AzureOpenAI
        env = _require("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_KEY")
        _client = AzureOpenAI(
            azure_endpoint=env["AZURE_OPENAI_ENDPOINT"],
            api_key=env["AZURE_OPENAI_KEY"],
            api_version=OPENAI_API_VERSION,
        )
    elif p == "openai":
        from openai import OpenAI
        env = _require("OPENAI_API_KEY")
        _client = OpenAI(api_key=env["OPENAI_API_KEY"])
    else:  # ollama — no key; connectivity failures surface per-call
        from openai import OpenAI
        base = os.environ.get("OLLAMA_BASE_URL") or _DEFAULTS["ollama"]["base_url"]
        _client = OpenAI(base_url=base, api_key="ollama")
    return _client


def compat_env() -> dict:
    """Legacy AZURE_OPENAI_*-keyed view of the active provider's config,
    so pre-toggle call sites (orchestrator._load_env()[...]) need no edits.
    Endpoint/key entries are placeholders off-azure: client() is the only
    thing that may use them, and it never reads this dict."""
    return {
        "AZURE_OPENAI_CHAT_DEPLOYMENT": chat_model(),
        "AZURE_OPENAI_EMBED_DEPLOYMENT": embed_model(),
        "AZURE_OPENAI_ENDPOINT": os.environ.get("AZURE_OPENAI_ENDPOINT", ""),
        "AZURE_OPENAI_KEY": os.environ.get("AZURE_OPENAI_KEY", ""),
    }


def check_or_exit():
    """Fail fast with a readable message (CLI entry points)."""
    try:
        provider()
        chat_model()
        embed_model()
        client()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
