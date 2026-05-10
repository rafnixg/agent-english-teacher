"""
infrastructure/rag.py - Local RAG (Retrieval-Augmented Generation) for English Teacher AI.

Uses ChromaDB with its built-in embedding model (ONNX, ~22 MB, downloads once).
No API key required. Data persists to ./rag_store/ on disk.

Two collections per session:
  • conversations_{session_id}  - individual Q&A turns
  • documents_{session_id}      - uploaded file content (chunked by paragraph)
"""

from __future__ import annotations

import re
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions

from infrastructure.logger import get_logger

_log = get_logger(__name__)

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────
_PERSIST_DIR = Path("./rag_store")
_MAX_CHUNK_CHARS = 800          # Max chars per document chunk
_RECENT_TURNS_WINDOW = 6        # Recent messages kept verbatim (not from RAG)
_RAG_TURNS_TO_RETRIEVE = 4      # Semantically relevant past turns to retrieve
_RAG_DOCS_TO_RETRIEVE = 3       # Relevant document chunks to retrieve
_MIN_CONTENT_LENGTH = 15        # Ignore very short messages (greetings, etc.)


def _safe_collection_name(session_id: str, prefix: str) -> str:
    """ChromaDB collection names: 3-63 chars, alphanumeric + hyphens, no leading/trailing hyphens."""
    raw = f"{prefix}-{session_id}"
    # Replace invalid chars with hyphens, strip leading/trailing hyphens
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "-", raw)
    sanitized = sanitized.strip("-")
    return sanitized[:63] or "default-collection"


def _chunk_text(text: str, max_chars: int = _MAX_CHUNK_CHARS) -> list[str]:
    """Split text into chunks by paragraph, respecting max_chars limit."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}".strip() if current else para
        else:
            if current:
                chunks.append(current)
            # If single paragraph is too long, split by sentence
            if len(para) > max_chars:
                for piece in textwrap.wrap(para, max_chars):
                    chunks.append(piece)
                current = ""
            else:
                current = para
    if current:
        chunks.append(current)
    return chunks or [text[:max_chars]]


# ─────────────────────────────────────────────────────────────
# RAGManager
# ─────────────────────────────────────────────────────────────
class RAGManager:
    """
    Manages two ChromaDB collections for a single chat session:
      1. conversations - stores every Q&A turn for semantic retrieval
      2. documents     - stores uploaded file content (chunked)

    Usage:
        rag = RAGManager(session_id)
        rag.add_turn("user", "How do phrasal verbs work?", "B1", ["phrasal verbs"])
        rag.add_turn("assistant", "Phrasal verbs are ...", "B1", [])
        context = rag.retrieve_context("tell me about phrasal verbs")
    """

    def __init__(self, session_id: str, persist_dir: str | Path = _PERSIST_DIR) -> None:
        self.session_id = session_id
        self._persist_dir = Path(persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)

        # Persistent ChromaDB client — data survives app restarts within a session
        self._client = chromadb.PersistentClient(path=str(self._persist_dir))

        # Use ChromaDB's default embedding function (ONNX, no API key needed)
        self._ef = embedding_functions.DefaultEmbeddingFunction()

        # Collection names
        self._conv_name = _safe_collection_name(session_id, "conv")
        self._doc_name = _safe_collection_name(session_id, "docs")

        # Get or create collections
        self._conversations = self._client.get_or_create_collection(
            name=self._conv_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )
        self._documents = self._client.get_or_create_collection(
            name=self._doc_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Write operations ──────────────────────────────────────

    def add_turn(
        self,
        role: str,
        content: str,
        level: str,
        topics: list[str],
    ) -> None:
        """Index a single conversation turn (user or assistant message)."""
        if not content or len(content.strip()) < _MIN_CONTENT_LENGTH:
            return

        # Strip HTML tags from assistant messages (level badges, etc.)
        clean_content = re.sub(r"<[^>]+>", "", content).strip()
        if len(clean_content) < _MIN_CONTENT_LENGTH:
            return

        turn_id = f"{self.session_id}-turn-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        self._conversations.add(
            ids=[turn_id],
            documents=[clean_content],
            metadatas=[{
                "role": role,
                "level": level,
                "topics": ", ".join(topics[:10]) if topics else "",
                "timestamp": datetime.now().isoformat(),
            }],
        )
        _log.debug("RAG add_turn | role=%s level=%s content_len=%d", role, level, len(clean_content))

    def add_document(
        self,
        content: str,
        filename: str,
        level: str,
        mime_type: str = "text/plain",
    ) -> int:
        """Index the text content of an uploaded file (chunked). Returns number of chunks added."""
        if not content or not content.strip():
            return 0

        chunks = _chunk_text(content)
        ids, documents, metadatas = [], [], []

        for i, chunk in enumerate(chunks):
            chunk_id = f"{self.session_id}-doc-{re.sub(r'[^a-z0-9]', '-', filename.lower())}-{i}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({
                "filename": filename,
                "mime_type": mime_type,
                "level": level,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "timestamp": datetime.now().isoformat(),
            })

        if ids:
            # Upsert to avoid duplicates if the same file is processed twice
            self._documents.upsert(ids=ids, documents=documents, metadatas=metadatas)

        _log.info("RAG add_document | filename=%s n_chunks=%d", filename, len(ids))
        return len(ids)

    # ── Read operations ───────────────────────────────────────

    def retrieve_context(
        self,
        query: str,
        n_turns: int = _RAG_TURNS_TO_RETRIEVE,
        n_docs: int = _RAG_DOCS_TO_RETRIEVE,
    ) -> dict:
        """
        Retrieve semantically relevant past turns and document chunks for a query.

        Returns:
            {
                "turns": [{"role": ..., "content": ..., "level": ..., "distance": ...}, ...],
                "doc_chunks": [{"filename": ..., "content": ..., "distance": ...}, ...],
                "has_context": bool,
            }
        """
        result: dict = {"turns": [], "doc_chunks": [], "has_context": False}

        if not query or not query.strip():
            return result

        # Query past conversation turns
        conv_count = self._conversations.count()
        if conv_count > 0:
            n_query = min(n_turns, conv_count)
            conv_results = self._conversations.query(
                query_texts=[query],
                n_results=n_query,
                include=["documents", "metadatas", "distances"],
            )
            for doc, meta, dist in zip(
                conv_results["documents"][0],
                conv_results["metadatas"][0],
                conv_results["distances"][0],
            ):
                # Cosine distance < 0.5 is reasonably relevant
                if dist < 0.5:
                    result["turns"].append({
                        "role": meta.get("role", "unknown"),
                        "content": doc,
                        "level": meta.get("level", ""),
                        "topics": meta.get("topics", ""),
                        "distance": round(dist, 3),
                    })

        # Query document chunks
        doc_count = self._documents.count()
        if doc_count > 0:
            n_query = min(n_docs, doc_count)
            doc_results = self._documents.query(
                query_texts=[query],
                n_results=n_query,
                include=["documents", "metadatas", "distances"],
            )
            for doc, meta, dist in zip(
                doc_results["documents"][0],
                doc_results["metadatas"][0],
                doc_results["distances"][0],
            ):
                if dist < 0.5:
                    result["doc_chunks"].append({
                        "filename": meta.get("filename", ""),
                        "content": doc,
                        "chunk_index": meta.get("chunk_index", 0),
                        "distance": round(dist, 3),
                    })

        result["has_context"] = bool(result["turns"] or result["doc_chunks"])
        _log.debug(
            "RAG retrieve | query_len=%d turns_found=%d docs_found=%d",
            len(query),
            len(result["turns"]),
            len(result["doc_chunks"]),
        )
        return result

    def format_context_for_prompt(self, context: dict) -> str:
        """
        Format retrieved RAG context into a string to inject into the system prompt.
        Returns empty string if no relevant context found.
        """
        if not context["has_context"]:
            return ""

        parts: list[str] = []

        if context["turns"]:
            parts.append("### Turnos relevantes de esta sesión (recuperados por similitud semántica):")
            for turn in context["turns"]:
                role_label = "Estudiante" if turn["role"] == "user" else "Tutor"
                parts.append(f"- [{role_label} · nivel {turn['level']}] {turn['content'][:300]}")

        if context["doc_chunks"]:
            parts.append("\n### Fragmentos relevantes de archivos subidos:")
            for chunk in context["doc_chunks"]:
                fname = chunk["filename"]
                parts.append(f"- [Archivo: {fname}] {chunk['content'][:400]}")

        return "\n".join(parts)

    # ── Stats & management ────────────────────────────────────

    def get_stats(self) -> dict:
        """Return stats about indexed content (for debug panel)."""
        return {
            "conversation_turns": self._conversations.count(),
            "document_chunks": self._documents.count(),
            "session_id": self.session_id,
            "persist_dir": str(self._persist_dir),
        }

    def clear_session(self) -> None:
        """Delete all collections for this session (clean start)."""
        try:
            self._client.delete_collection(self._conv_name)
        except Exception:
            pass
        try:
            self._client.delete_collection(self._doc_name)
        except Exception:
            pass
        # Re-create empty
        self._conversations = self._client.get_or_create_collection(
            name=self._conv_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )
        self._documents = self._client.get_or_create_collection(
            name=self._doc_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )
