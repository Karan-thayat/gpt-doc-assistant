import os
import re
import hashlib
import numpy as np
from dotenv import load_dotenv

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-5")
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower()
EMBEDDING_FALLBACK_ENABLED = (
    os.getenv("EMBEDDING_FALLBACK_ENABLED", "true").strip().lower() == "true"
)
LOCAL_EMBEDDING_DIM = int(os.getenv("LOCAL_EMBEDDING_DIM", "1536"))


def _build_openai_client():
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if OpenAI is None or not api_key:
        return None
    try:
        return OpenAI(api_key=api_key)
    except Exception:
        return None


client = _build_openai_client()


def _local_embedding(text):
    if LOCAL_EMBEDDING_DIM <= 0:
        raise ValueError("LOCAL_EMBEDDING_DIM must be > 0")

    vec = np.zeros(LOCAL_EMBEDDING_DIM, dtype=np.float32)
    tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())

    if not tokens:
        tokens = [text.lower()]

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], byteorder="big") % LOCAL_EMBEDDING_DIM
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        weight = 1.0 + (digest[5] / 255.0) * 0.25
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm

    return vec.tolist()


def _use_local_embedding_provider():
    if EMBEDDING_PROVIDER == "local":
        return True
    if EMBEDDING_PROVIDER == "openai":
        return False
    return client is None


def chunk_text(text, chunk_size=1200, overlap=200):
    text = (text or "").strip()
    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    text_length = len(text)
    step = chunk_size - overlap

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks

def get_embedding(text):
    text = (text or "").strip()
    if not text:
        raise ValueError("Text is required to generate an embedding")

    if _use_local_embedding_provider():
        return _local_embedding(text)

    if client is None:
        if EMBEDDING_FALLBACK_ENABLED:
            return _local_embedding(text)
        raise RuntimeError("OpenAI client is not configured")

    try:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text
        )
        return response.data[0].embedding
    except Exception:
        if EMBEDDING_PROVIDER == "openai" or not EMBEDDING_FALLBACK_ENABLED:
            raise
        return _local_embedding(text)

def ask_gpt(context, question):
    context = (context or "").strip()
    question = (question or "").strip()

    if not question:
        raise ValueError("Question is required")

    if client is None:
        raise RuntimeError("OpenAI client is not configured for chat")

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an enterprise workflow assistant. "
                    "Answer using the provided context first. "
                    "If context is insufficient, clearly state uncertainty."
                ),
            },
            {"role": "user", "content": f"Context: {context}\nQuestion: {question}"}
        ]
    )
    return response.choices[0].message.content