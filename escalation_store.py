#!/usr/bin/env python3
"""
Escalation queue store for the Revibe API — data layer ONLY.

Nothing imports this yet: no endpoint, no routing impact. A later part wires
it to an /escalate endpoint and the admin review flow.

Escalated queries are appended to a JSONL file (same append-only style as
feedback_store). A record is never rewritten in place: resolving appends an
updated copy with the same id, and readers fold the log latest-record-wins,
so the file doubles as an audit history.

Path / env var:
  ESCALATION_STORE — the JSONL file. Default: /home/data/escalations.jsonl
                     when /home/data exists (Azure App Service persistent
                     disk), else ./data/escalations/escalations.jsonl for
                     local dev.

Record shape:
  {id, ts, question, routed_domain_or_null, fused_confidence,
   status ("open"|"resolved"), escalated_by, assigned_domain,
   resolved_by, resolved_ts}
"""

import json
import os
import threading
import time
import uuid

STORE_PATH = os.environ.get(
    "ESCALATION_STORE",
    os.path.join("/home/data", "escalations.jsonl")
    if os.path.isdir("/home/data")
    else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "data", "escalations", "escalations.jsonl"))

_lock = threading.Lock()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _append(record: dict):
    os.makedirs(os.path.dirname(STORE_PATH), exist_ok=True)
    with open(STORE_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _fold() -> dict:
    """Current state: {id: record}, folding the log latest-record-wins."""
    state = {}
    try:
        with open(STORE_PATH, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    state[record["id"]] = record
                except (json.JSONDecodeError, TypeError, KeyError):
                    continue  # one bad line never poisons the store
    except FileNotFoundError:
        pass
    return state


def add_escalation(question: str, routed_domain_or_null=None,
                   fused_confidence=None, escalated_by: str = "") -> dict:
    """Append a new OPEN escalation; returns the stored record."""
    question = (question or "").strip()
    if not question:
        raise ValueError("question is empty")
    record = {
        "id": uuid.uuid4().hex,
        "ts": _now(),
        "question": question,
        "routed_domain_or_null": routed_domain_or_null or None,
        "fused_confidence": fused_confidence,
        "status": "open",
        "escalated_by": escalated_by or None,
        "assigned_domain": None,
        "resolved_by": None,
        "resolved_ts": None,
    }
    with _lock:
        _append(record)
    return record


def list_escalations(status_filter=None) -> list:
    """Current records, oldest first. status_filter: None|'open'|'resolved'."""
    if status_filter not in (None, "open", "resolved"):
        raise ValueError("status_filter must be None, 'open' or 'resolved'")
    with _lock:
        records = list(_fold().values())
    if status_filter:
        records = [r for r in records if r.get("status") == status_filter]
    return sorted(records, key=lambda r: (r.get("ts") or "", r["id"]))


def count_for_user_today(username: str) -> int:
    """How many escalations this user filed today (local time) — used by
    the /escalate endpoint's per-user daily rate limit."""
    today = time.strftime("%Y-%m-%d")
    with _lock:
        records = list(_fold().values())
    return sum(1 for r in records
               if r.get("escalated_by") == username
               and (r.get("ts") or "").startswith(today))


def resolve_escalation(esc_id: str, assigned_domain: str,
                       admin_username: str) -> dict:
    """Mark an open escalation resolved; returns the updated record.

    Raises KeyError for an unknown id, ValueError if already resolved.
    """
    if not (assigned_domain or "").strip():
        raise ValueError("assigned_domain is empty")
    with _lock:
        state = _fold()
        if esc_id not in state:
            raise KeyError(f"no escalation with id {esc_id!r}")
        record = dict(state[esc_id])
        if record.get("status") == "resolved":
            raise ValueError(f"escalation {esc_id!r} is already resolved")
        record.update({
            "status": "resolved",
            "assigned_domain": assigned_domain.strip(),
            "resolved_by": admin_username or None,
            "resolved_ts": _now(),
        })
        _append(record)
    return record
