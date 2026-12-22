import json
import sqlite3
from datetime import datetime

DB_PATH = "chat_history.db"


def connect():
    return sqlite3.connect(DB_PATH)


def init_db():
    """Create the tables, and upgrade an older database that was made before accounts existed."""
    conn = connect()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            created_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            title TEXT,
            filename TEXT,
            collection_name TEXT,
            summary TEXT,
            created_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            role TEXT,
            content TEXT,
            chart_data TEXT,
            created_at TEXT
        )
    """)
    if "user_id" not in [row[1] for row in c.execute("PRAGMA table_info(sessions)")]:
        c.execute("ALTER TABLE sessions ADD COLUMN user_id INTEGER")
    c.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions (user_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id)")
    conn.commit()
    conn.close()


def create_session(user_id, title, filename=None, collection_name=None, summary=None):
    conn = connect()
    c = conn.cursor()
    c.execute(
        "INSERT INTO sessions (user_id, title, filename, collection_name, summary, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, title, filename, collection_name, summary, datetime.now().isoformat()),
    )
    session_id = c.lastrowid
    conn.commit()
    conn.close()
    return session_id


def _owns(c, session_id, user_id):
    c.execute("SELECT 1 FROM sessions WHERE id = ? AND user_id = ?", (session_id, user_id))
    return c.fetchone() is not None


def save_message(session_id, user_id, role, content, chart_data=None):
    conn = connect()
    c = conn.cursor()
    try:
        if not _owns(c, session_id, user_id):
            raise PermissionError("This chat does not belong to the signed-in user.")
        chart_json = json.dumps(chart_data) if chart_data else None
        c.execute(
            "INSERT INTO messages (session_id, role, content, chart_data, created_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, chart_json, datetime.now().isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def get_sessions(user_id):
    conn = connect()
    c = conn.cursor()
    c.execute("SELECT id, title, created_at FROM sessions WHERE user_id = ? ORDER BY created_at DESC", (user_id,))
    rows = c.fetchall()
    conn.close()
    return rows


def get_session_info(session_id, user_id):
    conn = connect()
    c = conn.cursor()
    c.execute("SELECT filename, collection_name, summary FROM sessions WHERE id = ? AND user_id = ?",
              (session_id, user_id))
    row = c.fetchone()
    conn.close()
    if row:
        return {"filename": row[0], "collection_name": row[1], "summary": row[2]}
    return None


def get_messages(session_id, user_id):
    conn = connect()
    c = conn.cursor()
    c.execute(
        "SELECT m.role, m.content, m.chart_data FROM messages m JOIN sessions s ON s.id = m.session_id "
        "WHERE m.session_id = ? AND s.user_id = ? ORDER BY m.id ASC",
        (session_id, user_id),
    )
    rows = c.fetchall()
    conn.close()
    messages = []
    for role, content, chart_json in rows:
        msg = {"role": role, "content": content}
        if chart_json:
            msg["chart_data"] = json.loads(chart_json)
        messages.append(msg)
    return messages


def delete_session(session_id, user_id):
    """Delete one of the user's chats. Returns the name of its search index so the caller can remove it too."""
    conn = connect()
    c = conn.cursor()
    try:
        c.execute("SELECT collection_name FROM sessions WHERE id = ? AND user_id = ?", (session_id, user_id))
        row = c.fetchone()
        if row is None:
            return None
        c.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        c.execute("DELETE FROM sessions WHERE id = ? AND user_id = ?", (session_id, user_id))
        conn.commit()
        return row[0]
    finally:
        conn.close()


def used_collection_names():
    """Names of every search index that a saved chat still uses (all users)."""
    conn = connect()
    try:
        return {row[0] for row in conn.execute("SELECT collection_name FROM sessions WHERE collection_name IS NOT NULL")}
    finally:
        conn.close()
