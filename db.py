import sqlite3
import json
import ast
from datetime import datetime, timezone
import numpy as np

conn = sqlite3.connect("documents.db", check_same_thread=False)
cur = conn.cursor()


def _parse_embedding(raw_embedding):
    if raw_embedding is None:
        return None

    if isinstance(raw_embedding, (list, tuple)):
        return np.array(raw_embedding, dtype=np.float32)

    if isinstance(raw_embedding, str):
        text = raw_embedding.strip()
        if not text:
            return None

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return None
        return np.array(parsed, dtype=np.float32)

    return None


def _cosine_similarity(vec_a, vec_b):
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def init_db():
    print("Creating SQLite table...")
    cur.execute(
        """
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        content TEXT,
        embedding TEXT,
        source TEXT DEFAULT 'manual',
        metadata TEXT DEFAULT '{}',
        created_at TEXT DEFAULT (datetime('now'))
    );
    """
    )
    conn.commit()
    print("SQLite DB ready")


def insert_doc(content, embedding, source="manual", metadata=None):
    metadata = metadata or {}
    cur.execute(
        "INSERT INTO documents (content, embedding, source, metadata, created_at) VALUES (?, ?, ?, ?, ?)",
        (
            content,
            json.dumps(list(embedding)),
            source,
            json.dumps(metadata),
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()


def search_similar(embedding, limit=3):
    query_vec = _parse_embedding(embedding)
    if query_vec is None:
        return []

    cur.execute(
        "SELECT id, content, source, metadata, created_at, embedding FROM documents WHERE embedding IS NOT NULL",
    )
    rows = cur.fetchall()
    scored = []

    for row in rows:
        doc_vec = _parse_embedding(row[5])
        if doc_vec is None or doc_vec.shape != query_vec.shape:
            continue

        similarity = _cosine_similarity(query_vec, doc_vec)

        metadata = row[3] or "{}"
        try:
            parsed_metadata = json.loads(metadata) if isinstance(metadata, str) else metadata
        except json.JSONDecodeError:
            parsed_metadata = {"raw": str(metadata)}

        scored.append(
            {
                "id": row[0],
                "content": row[1],
                "source": row[2],
                "metadata": parsed_metadata,
                "created_at": row[4],
                "similarity": similarity,
                "distance": 1.0 - similarity,
            }
        )

    scored.sort(key=lambda item: item["similarity"], reverse=True)
    return scored[:limit]


def count_documents():
    cur.execute("SELECT COUNT(*) FROM documents")
    row = cur.fetchone()
    return int(row[0]) if row else 0


def list_recent_documents(limit=10):
    cur.execute(
        "SELECT id, source, created_at, substr(content, 1, 200) AS preview FROM documents ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = cur.fetchall()
    return [
        {
            "id": row[0],
            "source": row[1],
            "created_at": row[2],
            "preview": row[3],
        }
        for row in rows
    ]