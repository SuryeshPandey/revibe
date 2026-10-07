#!/usr/bin/env python3
"""
Per-domain enabled/disabled state for the Revibe orchestrator — data ONLY.

A tiny JSON file {domain_key: bool}. Every domain defaults to ENABLED:
a missing file, a missing key, or an unreadable file all mean "enabled",
so this store can never take the whole bot down. is_enabled() reads the
file per call — that is what makes a toggle take effect on the very next
request with NO server restart (the registry itself is read per-query;
see the inspection notes in domains.py / orchestrator.py).

Path / env var:
  DOMAIN_STATE_STORE — the JSON file. Default: /home/data/domain_state.json
                       when /home/data exists (Azure App Service persistent
                       disk), else ./data/domain_state/domain_state.json
                       for local dev (same pattern as escalation_store).
"""

import json
import os
import tempfile
import threading

STORE_PATH = os.environ.get(
    "DOMAIN_STATE_STORE",
    os.path.join("/home/data", "domain_state.json")
    if os.path.isdir("/home/data")
    else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "data", "domain_state", "domain_state.json"))

_lock = threading.Lock()


def _read_state() -> dict:
    """The raw {key: bool} map; {} (all enabled) on any read problem."""
    try:
        with open(STORE_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def is_enabled(key: str) -> bool:
    """Is this domain currently connected? Default True (fail-open)."""
    with _lock:
        return bool(_read_state().get(key, True))


def all_state() -> dict:
    """The stored map (keys absent from it are implicitly enabled)."""
    with _lock:
        return dict(_read_state())


def set_enabled(key: str, enabled: bool):
    """Persist one domain's enabled flag (atomic write, like auth_store)."""
    with _lock:
        state = _read_state()
        state[key] = bool(enabled)
        os.makedirs(os.path.dirname(STORE_PATH), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(STORE_PATH),
                                   prefix=".domain-state-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(state, fh, indent=2)
            os.replace(tmp, STORE_PATH)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
