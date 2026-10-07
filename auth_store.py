#!/usr/bin/env python3
"""
User accounts + session tokens for the Revibe API.

Accounts live in a single JSON file (dict keyed by username) written
atomically under a lock. Passwords are bcrypt-hashed — never stored,
returned, or logged in plaintext. Sessions are stateless JWTs (HS256).

Paths / env vars:
  AUTH_STORE        — accounts file. Default: /home/data/users.json when
                      /home/data exists (Azure App Service persistent disk,
                      same disk FEEDBACK_STORE should point at), else
                      ./data/auth/users.json for local dev.
  AUTH_JWT_SECRET   — HMAC secret for session tokens (use ≥32 random
                      bytes, e.g. `openssl rand -hex 32`). If unset, a
                      random per-process secret is generated (works, but
                      tokens die on restart — set it in production).
  AUTH_TOKEN_TTL_HOURS — token lifetime, default 24.
  ADMIN_USER / ADMIN_PASS — seed ONE admin account at startup via
                      seed_admin(); both unset/blank → seeding is skipped
                      with a log line (no crash, no hardcoded fallback).
"""

import json
import os
import re
import secrets
import tempfile
import threading
import time

import bcrypt
import jwt
from dotenv import load_dotenv

load_dotenv()

AZURE_DATA_DIR = "/home/data"   # App Service persistent disk mount


def _default_store(filename: str, local_subdir: str) -> str:
    if os.path.isdir(AZURE_DATA_DIR):
        return os.path.join(AZURE_DATA_DIR, filename)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", local_subdir, filename)


STORE_PATH = os.environ.get("AUTH_STORE",
                            _default_store("users.json", "auth"))

_JWT_ALGO = "HS256"
_JWT_SECRET = os.environ.get("AUTH_JWT_SECRET")
if not _JWT_SECRET:
    _JWT_SECRET = secrets.token_hex(32)
    print("[auth] AUTH_JWT_SECRET not set — using a random per-process "
          "secret (tokens will not survive a restart).", flush=True)
TOKEN_TTL_SECONDS = int(
    float(os.environ.get("AUTH_TOKEN_TTL_HOURS", "24")) * 3600)

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD_CHARS = 8
MAX_PASSWORD_BYTES = 72          # bcrypt's hard input limit

_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# File store (atomic read/write under the lock)                                #
# --------------------------------------------------------------------------- #

def _read_users() -> dict:
    try:
        with open(STORE_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_users(users: dict):
    os.makedirs(os.path.dirname(STORE_PATH), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(STORE_PATH),
                               prefix=".users-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(users, fh, indent=2)
        os.replace(tmp, STORE_PATH)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _public(user: dict) -> dict:
    """User dict safe to return/log — never includes the password hash."""
    return {"username": user["username"], "role": user["role"],
            "created_ts": user.get("created_ts")}


# --------------------------------------------------------------------------- #
# Accounts                                                                     #
# --------------------------------------------------------------------------- #

def validate_credentials(username: str, password: str):
    """Return an error string for bad input, or None if acceptable."""
    if not USERNAME_RE.match(username or ""):
        return ("username must be 3-32 characters: letters, digits, "
                "'_', '.', '-'")
    if len(password or "") < MIN_PASSWORD_CHARS:
        return f"password must be at least {MIN_PASSWORD_CHARS} characters"
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        return f"password must be at most {MAX_PASSWORD_BYTES} bytes"
    return None


def create_user(username: str, password: str, role: str = "user") -> dict:
    """Create an account (bcrypt-hashed password). Raises ValueError."""
    error = validate_credentials(username, password)
    if error:
        raise ValueError(error)
    if role not in ("user", "admin"):
        raise ValueError("role must be 'user' or 'admin'")
    hashed = bcrypt.hashpw(password.encode("utf-8"),
                           bcrypt.gensalt()).decode("ascii")
    with _lock:
        users = _read_users()
        if username in users:
            raise ValueError("username already exists")
        users[username] = {
            "username": username,
            "password_hash": hashed,
            "role": role,
            "created_ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        _write_users(users)
    return _public(users[username])


def verify_user(username: str, password: str):
    """Check credentials; return the public user dict, or None if wrong."""
    with _lock:
        user = _read_users().get(username or "")
    if not user:
        # Burn a comparable amount of time so a missing username is not
        # distinguishable from a wrong password by response timing.
        bcrypt.checkpw(b"x", bcrypt.hashpw(b"y", bcrypt.gensalt(4)))
        return None
    try:
        ok = bcrypt.checkpw((password or "").encode("utf-8")[:MAX_PASSWORD_BYTES],
                            user["password_hash"].encode("ascii"))
    except ValueError:
        return None
    return _public(user) if ok else None


def get_user(username: str):
    with _lock:
        user = _read_users().get(username or "")
    return _public(user) if user else None


def seed_admin():
    """Create the admin account from ADMIN_USER/ADMIN_PASS if absent."""
    username = (os.environ.get("ADMIN_USER") or "").strip()
    password = os.environ.get("ADMIN_PASS") or ""
    if not username or not password:
        print("[auth] ADMIN_USER/ADMIN_PASS not set — no admin account "
              "seeded.", flush=True)
        return None
    if get_user(username):
        print(f"[auth] admin account '{username}' already exists — "
              "seeding skipped.", flush=True)
        return None
    try:
        user = create_user(username, password, role="admin")
    except ValueError as exc:
        print(f"[auth] admin seeding failed: {exc}", flush=True)
        return None
    print(f"[auth] seeded admin account '{username}'.", flush=True)
    return user


# --------------------------------------------------------------------------- #
# Session tokens (stateless JWT)                                               #
# --------------------------------------------------------------------------- #

def issue_token(username: str, role: str) -> dict:
    now = int(time.time())
    token = jwt.encode(
        {"sub": username, "role": role,
         "iat": now, "exp": now + TOKEN_TTL_SECONDS},
        _JWT_SECRET, algorithm=_JWT_ALGO)
    return {"token": token, "token_type": "bearer",
            "expires_in": TOKEN_TTL_SECONDS}


def verify_token(token: str):
    """Return {"username", "role"} for a valid unexpired token, else None.

    The role is re-read from the store so a role change (or a deleted
    account) takes effect without waiting for the token to expire.
    """
    try:
        claims = jwt.decode(token or "", _JWT_SECRET, algorithms=[_JWT_ALGO])
    except jwt.InvalidTokenError:
        return None
    user = get_user(claims.get("sub", ""))
    if not user:
        return None
    return {"username": user["username"], "role": user["role"]}
