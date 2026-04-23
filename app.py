from flask import Flask, request, jsonify, render_template_string
from db import init_db, insert_doc, search_similar, count_documents, list_recent_documents
from embeddings import get_embedding, ask_gpt, chunk_text
from datetime import datetime, timezone
import os
import threading

app = Flask(__name__)
WORKFLOW_TOKEN = os.getenv("WORKFLOW_TOKEN", "")
DB_READY = False
DB_INIT_ERROR = None
DB_INIT_BLOCKING = os.getenv("DB_INIT_BLOCKING", "false").lower() == "true"

def _initialize_db():
    global DB_READY, DB_INIT_ERROR
    print("Initializing DB...")
    try:
        init_db()
        DB_READY = True
        DB_INIT_ERROR = None
        print("DB Initialized successfully")
    except Exception as exc:
        DB_READY = False
        DB_INIT_ERROR = str(exc)
        print(f"DB initialization failed at startup: {exc}")
        print("Server started; DB-backed endpoints will fail until DB connectivity is fixed.")


if DB_INIT_BLOCKING:
    _initialize_db()
else:
    threading.Thread(target=_initialize_db, daemon=True).start()


@app.route("/")
def home():
    return jsonify({
        "service": "GPT-5 Enterprise Workflow Assistant",
        "status": "running",
        "db_ready": DB_READY,
        "db_init_error": DB_INIT_ERROR,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoints": [
            "/ui",
            "/api/v1/documents",
            "/api/v1/search",
            "/api/v1/chat",
            "/api/v1/workflows/index",
            "/api/v1/workflows/alerts",
            "/api/v1/workflows/daily-report",
        ],
    })


@app.route("/ui", methods=["GET"])
def simple_ui():
        return render_template_string(
                """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Doc Assistant UI</title>
    <style>
        :root {
            --bg: #f6f7fb;
            --card: #ffffff;
            --text: #1b1f2a;
            --muted: #5f6780;
            --accent: #0c7d69;
            --accent-soft: #e6f5f1;
            --border: #dde3ef;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: Segoe UI, Tahoma, sans-serif;
            background: radial-gradient(circle at top right, #d9ece8 0%, var(--bg) 45%);
            color: var(--text);
        }
        .wrap {
            max-width: 900px;
            margin: 24px auto;
            padding: 0 16px;
            display: grid;
            gap: 16px;
        }
        .card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px;
        }
        h1 { margin: 0 0 6px; font-size: 1.6rem; }
        h2 { margin: 0 0 12px; font-size: 1.1rem; }
        p { margin: 0; color: var(--muted); }
        textarea, input {
            width: 100%;
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 10px;
            margin-top: 8px;
            font-size: 0.95rem;
            font-family: inherit;
            background: #fff;
        }
        textarea { min-height: 120px; resize: vertical; }
        button {
            border: none;
            border-radius: 8px;
            padding: 10px 14px;
            margin-top: 10px;
            background: var(--accent);
            color: #fff;
            cursor: pointer;
            font-weight: 600;
        }
        button:hover { opacity: 0.95; }
        .result {
            margin-top: 10px;
            background: var(--accent-soft);
            border-radius: 8px;
            padding: 10px;
            white-space: pre-wrap;
            font-size: 0.9rem;
        }
    </style>
</head>
<body>
    <div class="wrap">
        <div class="card">
            <h1>GPT Doc Assistant</h1>
            <p>Ingest documents with chunking, then run semantic search and chat.</p>
        </div>

        <div class="card">
            <h2>Ingest Document</h2>
            <textarea id="docText" placeholder="Paste document text..."></textarea>
            <input id="docSource" placeholder="Source (optional)" value="manual" />
            <button onclick="ingestDoc()">Index Document</button>
            <div id="ingestResult" class="result"></div>
        </div>

        <div class="card">
            <h2>Semantic Search</h2>
            <input id="searchQuery" placeholder="Type search query..." />
            <button onclick="searchDocs()">Search</button>
            <div id="searchResult" class="result"></div>
        </div>

        <div class="card">
            <h2>Chat</h2>
            <input id="chatQuestion" placeholder="Ask a question..." />
            <button onclick="askChat()">Ask</button>
            <div id="chatResult" class="result"></div>
        </div>
    </div>

    <script>
        async function postJson(url, payload) {
            const res = await fetch(url, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            return await res.json();
        }

        async function ingestDoc() {
            const text = document.getElementById('docText').value;
            const source = document.getElementById('docSource').value || 'manual';
            const out = document.getElementById('ingestResult');
            out.textContent = 'Indexing...';
            try {
                const data = await postJson('/api/v1/documents', { text, source, metadata: {} });
                out.textContent = JSON.stringify(data, null, 2);
            } catch (err) {
                out.textContent = 'Error: ' + err.message;
            }
        }

        async function searchDocs() {
            const query = document.getElementById('searchQuery').value;
            const out = document.getElementById('searchResult');
            out.textContent = 'Searching...';
            try {
                const data = await postJson('/api/v1/search', { query, top_k: 5 });
                out.textContent = JSON.stringify(data, null, 2);
            } catch (err) {
                out.textContent = 'Error: ' + err.message;
            }
        }

        async function askChat() {
            const question = document.getElementById('chatQuestion').value;
            const out = document.getElementById('chatResult');
            out.textContent = 'Thinking...';
            try {
                const data = await postJson('/api/v1/chat', { question, top_k: 5 });
                out.textContent = JSON.stringify(data, null, 2);
            } catch (err) {
                out.textContent = 'Error: ' + err.message;
            }
        }
    </script>
</body>
</html>
                """
        )


def _require_json():
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 415
    return None


def _workflow_authorized():
    if not WORKFLOW_TOKEN:
        return True
    return request.headers.get("X-Workflow-Token") == WORKFLOW_TOKEN


@app.route("/api/v1/documents", methods=["POST"])
def ingest_document():
    try:
        json_error = _require_json()
        if json_error:
            return json_error

        data = request.json
        text = (data.get("text") or "").strip()
        source = (data.get("source") or "manual").strip()
        metadata = data.get("metadata") or {}

        if not text:
            return jsonify({"error": "No text provided"}), 400

        if not isinstance(metadata, dict):
            return jsonify({"error": "metadata must be a JSON object"}), 400

        chunk_size = int(data.get("chunk_size", 1200))
        chunk_overlap = int(data.get("chunk_overlap", 200))
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)

        if not chunks:
            return jsonify({"error": "No valid text chunks generated"}), 400

        print(f"Generating embeddings for {len(chunks)} chunks...")
        indexed = 0

        for i, chunk in enumerate(chunks):
            embedding = get_embedding(chunk)
            chunk_metadata = {
                **metadata,
                "chunk_index": i,
                "chunk_count": len(chunks),
            }
            insert_doc(chunk, embedding, source=source, metadata=chunk_metadata)
            indexed += 1

        return jsonify({
            "message": "Document indexed successfully",
            "source": source,
            "content_length": len(text),
            "chunks_indexed": indexed,
        }), 201

    except Exception as e:
        print("INGEST ERROR:", e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/search", methods=["POST"])
def search_documents():
    try:
        json_error = _require_json()
        if json_error:
            return json_error

        data = request.json
        query = (data.get("query") or "").strip()
        top_k = int(data.get("top_k", 5))

        if not query:
            return jsonify({"error": "No query provided"}), 400

        if top_k < 1 or top_k > 20:
            return jsonify({"error": "top_k must be between 1 and 20"}), 400

        query_embedding = get_embedding(query)
        results = search_similar(query_embedding, limit=top_k)

        return jsonify({
            "query": query,
            "count": len(results),
            "results": results,
        })

    except Exception as e:
        print("SEARCH ERROR:", e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/chat", methods=["POST"])
def chat():
    try:
        json_error = _require_json()
        if json_error:
            return json_error

        data = request.json
        question = (data.get("question") or "").strip()
        top_k = int(data.get("top_k", 5))

        if not question:
            return jsonify({"error": "No question provided"}), 400

        if top_k < 1 or top_k > 20:
            return jsonify({"error": "top_k must be between 1 and 20"}), 400

        print("Generating query embedding...")
        query_embedding = get_embedding(question)

        print("Searching similar documents...")
        docs = search_similar(query_embedding, limit=top_k)

        context = "\n\n".join([doc["content"] for doc in docs])

        print("Calling GPT...")
        answer = ask_gpt(context, question)

        return jsonify({
            "answer": answer,
            "context_used": docs,
            "document_count": len(docs),
        })

    except Exception as e:
        print("CHAT ERROR:", e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/workflows/index", methods=["POST"])
def workflow_index_documents():
    try:
        json_error = _require_json()
        if json_error:
            return json_error

        if not _workflow_authorized():
            return jsonify({"error": "Unauthorized workflow request"}), 401

        data = request.json
        documents = data.get("documents") or []
        source = (data.get("source") or "n8n").strip()

        if not isinstance(documents, list) or len(documents) == 0:
            return jsonify({"error": "documents must be a non-empty array"}), 400

        indexed = 0
        failures = []

        for idx, item in enumerate(documents):
            try:
                text = (item.get("text") or "").strip()
                metadata = item.get("metadata") or {}
                if not text:
                    raise ValueError("text is required")

                chunk_size = int(item.get("chunk_size", data.get("chunk_size", 1200)))
                chunk_overlap = int(item.get("chunk_overlap", data.get("chunk_overlap", 200)))
                chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)

                if not chunks:
                    raise ValueError("No valid text chunks generated")

                for i, chunk in enumerate(chunks):
                    embedding = get_embedding(chunk)
                    chunk_metadata = {
                        **metadata,
                        "chunk_index": i,
                        "chunk_count": len(chunks),
                    }
                    insert_doc(chunk, embedding, source=source, metadata=chunk_metadata)
                    indexed += 1
            except Exception as exc:
                failures.append({"index": idx, "error": str(exc)})

        return jsonify({
            "message": "Workflow indexing completed",
            "indexed": indexed,
            "failed": len(failures),
            "failures": failures,
        })

    except Exception as e:
        print("WORKFLOW INDEX ERROR:", e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/workflows/daily-report", methods=["GET"])
def workflow_daily_report():
    try:
        if not _workflow_authorized():
            return jsonify({"error": "Unauthorized workflow request"}), 401

        total = count_documents()
        recent = list_recent_documents(limit=10)

        return jsonify({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_documents": total,
            "recent_documents": recent,
        })

    except Exception as e:
        print("DAILY REPORT ERROR:", e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/workflows/alerts", methods=["GET"])
def workflow_alerts():
    try:
        if not _workflow_authorized():
            return jsonify({"error": "Unauthorized workflow request"}), 401

        total = count_documents()
        alerts = []

        if total == 0:
            alerts.append({
                "severity": "high",
                "message": "No indexed documents found. Trigger ingestion workflow.",
            })
        elif total < 5:
            alerts.append({
                "severity": "medium",
                "message": "Document corpus is small. Consider increasing ingestion frequency.",
            })

        return jsonify({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_documents": total,
            "alerts": alerts,
        })

    except Exception as e:
        print("ALERTS ERROR:", e)
        return jsonify({"error": str(e)}), 500


# Backward-compatible aliases
@app.route("/upload", methods=["POST"])
def upload_alias():
    return ingest_document()


@app.route("/ask", methods=["POST"])
def ask_alias():
    return chat()


# Run server
if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))