"""Long-term conversation recall for David.

The rolling `conversation.json` window in jarvis.py only keeps the last few
turns. This module gives David semantic recall over the ENTIRE history: every
substantive turn is embedded (via the already-resident Ollama `nomic-embed-text`
model — no PyTorch, no GPU) and stored in an embedded Chroma DB. Before David
answers, the current question is used to pull back the handful of most relevant
past turns, which jarvis injects into the system prompt.

Design rules:
  * Fail soft. If Ollama embeddings or Chroma are unavailable, every function
    is a no-op that returns None/False — David keeps working, just without
    long-term recall. It must never raise into the main loop.
  * Reuse Ollama. Embeddings hit the same host as the chat brain.
  * Zero extra services. Chroma persists to ~/.jarvis/chroma on disk.
"""

from __future__ import annotations

import hashlib
import os
import time

import requests

# Derive the Ollama base from the chat URL jarvis already uses, so a custom
# OLLAMA_URL (remote host, alt port) carries over to embeddings automatically.
_CHAT_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
_OLLAMA_BASE = _CHAT_URL.split("/api/")[0]
EMBED_URL = f"{_OLLAMA_BASE}/api/embeddings"
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBED_TIMEOUT = int(os.getenv("EMBED_TIMEOUT", "60"))

MEMORY_DIR = os.path.expanduser("~/.jarvis")
CHROMA_DIR = os.path.join(MEMORY_DIR, "chroma")
COLLECTION = "conversations"

# Chroma cosine space returns distance = 1 - cosine_similarity. Keep a recalled
# turn only if it clears this similarity bar, so unrelated chatter isn't dredged
# up as spurious "context". Tune via MEMORY_RECALL_MIN_SIM.
MIN_SIMILARITY = float(os.getenv("MEMORY_RECALL_MIN_SIM", "0.60"))

_collection = None  # lazy Chroma collection handle
_disabled = False   # set True after a hard init failure so we stop retrying


def _log(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}".rstrip(), flush=True)


def _get_collection():
    """Lazily open (or create) the persistent Chroma collection. Returns None on failure."""
    global _collection, _disabled
    if _collection is not None:
        return _collection
    if _disabled:
        return None
    try:
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(
            path=CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False, allow_reset=False),
        )
        # We supply our own embeddings, so no embedding_function is attached.
        _collection = client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        return _collection
    except Exception as exc:
        _disabled = True
        _log("WARN", f"Vector memory disabled (Chroma init failed): {exc}")
        return None


def _embed(text: str, *, is_query: bool) -> list[float] | None:
    """Embed text via Ollama. nomic-embed-text wants task prefixes for best retrieval."""
    if not text or not text.strip():
        return None
    prefix = "search_query: " if is_query else "search_document: "
    try:
        resp = requests.post(
            EMBED_URL,
            json={"model": EMBED_MODEL, "prompt": prefix + text, "keep_alive": "8h"},
            timeout=EMBED_TIMEOUT,
        )
        resp.raise_for_status()
        vec = resp.json().get("embedding")
        return vec if vec else None
    except Exception as exc:
        _log("WARN", f"Embedding failed: {exc}")
        return None


def _turn_id(user_text: str, assistant_reply: str) -> str:
    """Stable id from content, so re-indexing the same turn (e.g. backfill) is idempotent."""
    h = hashlib.sha1(f"{user_text}\x00{assistant_reply}".encode("utf-8")).hexdigest()
    return f"turn-{h[:16]}"


def index_turn(user_text: str, assistant_reply: str) -> bool:
    """Store one exchange for future recall. Returns True if stored. Safe to call on any turn."""
    user_text = (user_text or "").strip()
    assistant_reply = (assistant_reply or "").strip()
    # Nothing worth remembering in bare acknowledgements / tool confirmations.
    if len(user_text) < 3 or len(assistant_reply) < 15:
        return False
    col = _get_collection()
    if col is None:
        return False
    doc = f"User: {user_text}\nDavid: {assistant_reply}"
    vec = _embed(doc, is_query=False)
    if vec is None:
        return False
    try:
        col.upsert(
            ids=[_turn_id(user_text, assistant_reply)],
            embeddings=[vec],
            documents=[doc],
            metadatas=[{"ts": time.time(), "user": user_text}],
        )
        return True
    except Exception as exc:
        _log("WARN", f"Vector memory upsert failed: {exc}")
        return False


def recall(query: str, k: int = 4) -> str | None:
    """Return a formatted block of the most relevant past turns, or None if nothing clears the bar."""
    query = (query or "").strip()
    if len(query) < 3:
        return None
    col = _get_collection()
    if col is None:
        return None
    try:
        if col.count() == 0:
            return None
    except Exception:
        return None
    vec = _embed(query, is_query=True)
    if vec is None:
        return None
    try:
        res = col.query(
            query_embeddings=[vec],
            n_results=min(k, 20),
            include=["documents", "distances"],
        )
    except Exception as exc:
        _log("WARN", f"Vector memory query failed: {exc}")
        return None

    docs = (res.get("documents") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    hits = []
    for doc, dist in zip(docs, dists):
        similarity = 1.0 - dist  # cosine space
        if similarity >= MIN_SIMILARITY:
            hits.append(doc)
    if not hits:
        return None
    joined = "\n---\n".join(hits)
    _log("MEMORY", f"Recalled {len(hits)} relevant past turn(s)")
    return joined


def backfill(messages: list[dict]) -> int:
    """One-time import of an existing [{'role','content'}, ...] history. Returns turns indexed."""
    count = 0
    pending_user = None
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            pending_user = content
        elif role == "assistant" and pending_user is not None:
            if index_turn(pending_user, content):
                count += 1
            pending_user = None
    if count:
        _log("MEMORY", f"Backfilled {count} past turn(s) into vector memory")
    return count


def stats() -> dict:
    """Small introspection helper for CLI/debugging."""
    col = _get_collection()
    if col is None:
        return {"available": False, "count": 0}
    try:
        return {"available": True, "count": col.count()}
    except Exception:
        return {"available": False, "count": 0}
