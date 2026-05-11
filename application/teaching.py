"""
application/teaching.py - Teaching application service.

Orchestrates the question-answer flow: appends user message to session state,
calls the LLM, appends the response, and indexes both turns into RAG.
"""

from __future__ import annotations

from datetime import datetime

from domain.services import extract_topics
from infrastructure.llm import call_openai_api
from infrastructure.logger import get_logger
from infrastructure.rag import RAGManager

_log = get_logger(__name__)


def process_question(question: str, session_state) -> None:
    """
    Process a user message and append the AI response to session state.

    Steps:
      1. Append user message to session_state.messages and chat_history.
      2. Extract learning topics and merge into session_state.user_topics.
      3. Call the LLM (streaming to the UI via call_openai_api).
      4. Append assistant response to session_state.messages and chat_history.
      5. Index both turns into RAG.
      6. Reset the level-changed flag.
    """
    current_level = session_state.selected_level
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    _log.info("process_question start | level=%s question_len=%d", current_level.split()[0], len(question))
    topics_before = len(session_state.user_topics)

    session_state.messages.append({"role": "user", "content": question})
    session_state.chat_history.append({
        "role": "user",
        "content": question,
        "timestamp": timestamp,
        "level": current_level,
    })

    session_state.user_topics = extract_topics(question, session_state.user_topics)
    session_state.chat_started = True
    session_state["rag_retrieval_count"] = session_state.get("rag_retrieval_count", 0) + 1

    response = call_openai_api(session_state)

    session_state.messages.append({"role": "assistant", "content": response})
    session_state.chat_history.append({
        "role": "assistant",
        "content": response,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "level": current_level,
    })

    # ── RAG: index this turn ─────────────────────────────────
    rag: RAGManager | None = getattr(session_state, "rag", None)
    if rag is not None:
        rag.add_turn("user", question, current_level, session_state.user_topics)
        rag.add_turn("assistant", response, current_level, [])

    # ── RAG distance tracking ─────────────────────────────────
    ctx = session_state.get("rag_last_context", {})
    all_distances = (
        [t["distance"] for t in ctx.get("turns", [])]
        + [c["distance"] for c in ctx.get("doc_chunks", [])]
    )
    if all_distances:
        session_state["rag_distance_sum"] = (
            session_state.get("rag_distance_sum", 0.0) + sum(all_distances)
        )
        session_state["rag_distance_n"] = (
            session_state.get("rag_distance_n", 0) + len(all_distances)
        )

    if getattr(session_state, "current_level_changed", False):
        session_state.current_level_changed = False

    topics_after = len(session_state.user_topics)
    _log.info(
        "process_question end | level=%s topics_delta=%d",
        current_level.split()[0],
        topics_after - topics_before,
    )
