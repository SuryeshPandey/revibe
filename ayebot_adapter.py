#!/usr/bin/env python3
"""
Standalone adapter for the Ayebot faculty chat API (NOT wired into the
orchestrator). Streams the SSE response and returns the orchestrator-style
result dict, extended with faculty_card / faculty_matches.

SSE contract (from recon):
  data: {"type":"session", ...}
  data: {"type":"token","content":"x"}          # repeated, char-by-char
  data: {"type":"professor_result","show_card":...,"card":{...},
         "matches":[{name,designation,school,photo_url,
                     research_highlight,research_summary,email}, ...]}
                                                # only for professor queries
  data: {"type":"done","sources":[...]}
  data: {"type":"error", ...}                   # -> graceful decline

General (non-professor) queries emit only tokens + done. Cabin/research
detail arrives in the token text, not the card.

CLI: python ayebot_adapter.py "Where does Dr. X sit?" [--url <override>]

This function NEVER raises — any failure returns a graceful decline dict.
"""

import json
import sys
import time
import uuid

import requests

# --------------------------------------------------------------------------- #
# CONFIG                                                                       #
# --------------------------------------------------------------------------- #

AYEBOT_URL = "https://api.ayebot.in/api/chat"   # public endpoint, no auth
CONNECT_TIMEOUT = 10        # seconds to establish the connection
READ_TIMEOUT = 25           # seconds between bytes AND total wall-clock cap

_DECLINE = {
    "answer": "I couldn't reach the faculty service right now—please try "
              "again.",
    "specialist": "Faculty (Ayebot)",
    "confidence": 0.0,
    "sources": [],
    "faculty_card": None,
    "faculty_matches": [],
    "ayebot_session_id": None,
}


def answer_question(question: str, session_id: str = None,
                    url: str = AYEBOT_URL) -> dict:
    """Stream one Ayebot chat turn; never raises.

    Pass the session_id returned by a previous turn to keep Ayebot's own
    conversation thread (so "yes" resolves against the last professor).
    """
    answer_parts: list = []
    card = None
    matches: list = []
    sources: list = []
    got_done = False
    used_session = session_id or str(uuid.uuid4())

    try:
        payload = {
            "message": question,
            "stream": True,
            "session_id": used_session,
        }
        started = time.time()
        with requests.post(url, json=payload, stream=True,
                           timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)) as resp:
            resp.raise_for_status()
            # Prefer the session id the SERVER reports (header or event).
            header_session = resp.headers.get("X-Session-ID")
            if header_session:
                used_session = header_session
            for raw in resp.iter_lines(decode_unicode=True):
                if time.time() - started > READ_TIMEOUT:
                    print("[ayebot] wall-clock read cap hit; using partial "
                          "stream", file=sys.stderr)
                    break
                if not raw or not raw.startswith("data:"):
                    continue
                try:
                    event = json.loads(raw[len("data:"):].strip())
                except (json.JSONDecodeError, ValueError):
                    continue  # malformed/partial line — skip
                etype = event.get("type")
                if etype == "session":
                    used_session = (event.get("session_id")
                                    or event.get("id") or used_session)
                elif etype == "token":
                    answer_parts.append(event.get("content") or "")
                elif etype == "professor_result":
                    card = event.get("card") or None
                    matches = event.get("matches") or []
                elif etype == "done":
                    sources = event.get("sources") or []
                    got_done = True
                    break
                elif etype == "error":
                    print(f"[ayebot] error event: "
                          f"{str(event)[:120]}", file=sys.stderr)
                    return dict(_DECLINE)
    except Exception as exc:
        print(f"[ayebot] {type(exc).__name__}: {str(exc)[:120]}",
              file=sys.stderr)
        return dict(_DECLINE)

    answer_text = "".join(answer_parts).strip()
    if not answer_text:
        print(f"[ayebot] empty stream (done={got_done})", file=sys.stderr)
        return dict(_DECLINE)

    return {
        "answer": answer_text,
        "specialist": "Faculty (Ayebot)",
        "confidence": 0.9,
        "sources": sources,
        "faculty_card": card,
        "faculty_matches": matches,
        "ayebot_session_id": used_session,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Test the Ayebot adapter.")
    ap.add_argument("question")
    ap.add_argument("--url", default=AYEBOT_URL,
                    help="override endpoint (for failure-path testing)")
    args = ap.parse_args()
    result = answer_question(args.question, url=args.url)
    print(json.dumps(result, indent=2, ensure_ascii=False))
