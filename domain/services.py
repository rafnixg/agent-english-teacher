"""
domain/services.py - Pure domain service for topic extraction.

The LLM call is injected at runtime (via llm_extract_fn) so this
module stays framework-independent and testable.
"""

from __future__ import annotations

import re
from typing import Callable


_STOPWORDS = {
    "that", "this", "with", "have", "from", "your", "they", "will",
    "what", "when", "which", "more", "some", "very", "just", "been",
}

_MAX_TOPICS = 30
_MIN_MESSAGE_LENGTH = 10


def extract_topics(
    message: str,
    current_topics: list[str],
    llm_extract_fn: Callable[[str], list[str]] | None = None,
) -> list[str]:
    """
    Merge new learning topics extracted from *message* into *current_topics*.

    If *llm_extract_fn* is provided, it is called first. On error (or when
    not provided), a simple regex fallback is used.

    Args:
        message: The user message to analyse.
        current_topics: The existing topic list for this session.
        llm_extract_fn: Optional callable that accepts the message string and
                        returns a list of topic strings.

    Returns:
        Updated topic list (at most _MAX_TOPICS entries, newest last).
    """
    if not message or len(message.strip()) < _MIN_MESSAGE_LENGTH:
        return current_topics

    new_topics: list[str] = []

    if llm_extract_fn is not None:
        try:
            new_topics = llm_extract_fn(message)
        except Exception:
            pass  # fall through to regex

    if not new_topics:
        words = re.findall(r"\b[a-zA-Z]{4,}\b", message.lower())
        new_topics = [w for w in words if w not in _STOPWORDS]

    updated = current_topics.copy()
    for t in new_topics:
        if t and t not in updated:
            updated.append(t)

    return updated[-_MAX_TOPICS:]
