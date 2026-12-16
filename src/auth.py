"""Accounts: usernames and passwords, stored in the same SQLite file as the chats.

Passwords are never stored. Only a salted scrypt hash is kept (Python standard library,
no extra package needed).
"""
import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from datetime import datetime

from src import chat_storage

_SCRYPT = dict(n=2 ** 14, r=8, p=1, dklen=32)
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")
MIN_PASSWORD = 8
MAX_PASSWORD = 128
MAX_ATTEMPTS = 5      # failed log-ins allowed ...
LOCK_SECONDS = 60     # ... before that username is locked for this long
_failed = {}          # username (lower case) -> [failure count, time of first recent failure]


def hash_password(password):
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, **_SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password, stored):
    try:
        scheme, salt_hex, digest_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt_hex), **_SCRYPT)
        return hmac.compare_digest(digest, bytes.fromhex(digest_hex))
    except (ValueError, AttributeError):
        return False


_DUMMY_HASH = hash_password("a password nobody uses")  # makes unknown usernames take as long as real ones


def validate_credentials(username, password):
    """Return an error message, or None when both are acceptable."""
    if not USERNAME_RE.match(username or ""):
        return "Username must be 3-30 characters: letters, numbers, dot, dash or underscore."
    if len(password or "") < MIN_PASSWORD:
        return f"Password must be at least {MIN_PASSWORD} characters."
    if len(password) > MAX_PASSWORD:
        return f"Password must be at most {MAX_PASSWORD} characters."
    if password.lower() == username.lower():
        return "Password must be different from the username."
    return None


def create_user(username, password):
    """Return (user, None) on success or (None, error message)."""
    username = (username or "").strip()
    error = validate_credentials(username, password)
    if error:
        return None, error
    conn = chat_storage.connect()
    try:
        first_user = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (username, hash_password(password), datetime.now().isoformat()),
        )
        user_id = cur.lastrowid
        if first_user:  # chats made before accounts existed go to the first account
            conn.execute("UPDATE sessions SET user_id = ? WHERE user_id IS NULL", (user_id,))
        conn.commit()
    except sqlite3.IntegrityError:
        return None, "That username is already taken."
    finally:
        conn.close()
    return {"id": user_id, "username": username}, None


def _lock_remaining(key):
    entry = _failed.get(key)
    if not entry:
        return 0
    count, first = entry
    elapsed = time.time() - first
    if elapsed > LOCK_SECONDS:
        _failed.pop(key, None)
        return 0
    return int(LOCK_SECONDS - elapsed) + 1 if count >= MAX_ATTEMPTS else 0


def authenticate(username, password):
    """Return (user, None) on success or (None, error message)."""
    username = (username or "").strip()
    key = username.lower()
    wait = _lock_remaining(key)
    if wait:
        return None, f"Too many failed attempts. Try again in {wait} seconds."
    conn = chat_storage.connect()
    try:
        row = conn.execute("SELECT id, username, password_hash FROM users WHERE username = ?", (username,)).fetchone()
    finally:
        conn.close()
    matches = verify_password(password or "", row[2] if row else _DUMMY_HASH)
    if row and matches:
        _failed.pop(key, None)
        return {"id": row[0], "username": row[1]}, None
    entry = _failed.setdefault(key, [0, time.time()])
    entry[0] += 1
    return None, "Wrong username or password."
