import sqlite3
import json
from datetime import datetime

DB_PATH = "chat_history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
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
    conn.commit()
    conn.close()

def create_session(title, filename=None, collection_name=None, summary=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO sessions (title, filename, collection_name, summary, created_at) VALUES (?, ?, ?, ?, ?)",
        (title, filename, collection_name, summary, datetime.now().isoformat()),
    )
    session_id = c.lastrowid
    conn.commit()
    conn.close()
    return session_id

def save_message(session_id, role, content, chart_data=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    chart_json = json.dumps(chart_data) if chart_data else None
    c.execute(
        "INSERT INTO messages (session_id, role, content, chart_data, created_at) VALUES (?, ?, ?, ?, ?)",
        (session_id, role, content, chart_json, datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()

def get_sessions():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, title, created_at FROM sessions ORDER BY created_at DESC")
    rows = c.fetchall()
    conn.close()
    return rows

def get_session_info(session_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT filename, collection_name, summary FROM sessions WHERE id = ?", (session_id,))
    row = c.fetchone()
    conn.close()
    if row:
        return {"filename": row[0], "collection_name": row[1], "summary": row[2]}
    return None

def get_messages(session_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT role, content, chart_data FROM messages WHERE session_id = ? ORDER BY id ASC", (session_id,))
    rows = c.fetchall()
    conn.close()
    messages = []
    for role, content, chart_json in rows:
        msg = {"role": role, "content": content}
        if chart_json:
            msg["chart_data"] = json.loads(chart_json)
        messages.append(msg)
    return messages

def delete_session(session_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    conn.commit()
    conn.close()