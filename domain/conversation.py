"""
domain/conversation.py - Conversation domain entities.

ConversationTurn: a single message in the chat (user or assistant).
LearningSession: aggregate root holding all turns and learner state.

No framework dependencies. Pure Python dataclasses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ConversationTurn:
    """A single message exchanged between the student and the tutor."""
    role: str           # "user" or "assistant"
    content: str
    timestamp: str
    level: str          # CEFR level at the time of this turn (e.g. "B1 (Intermedio)")
    topics: list[str] = field(default_factory=list)


@dataclass
class LearningSession:
    """
    Aggregate root for a single learning session.

    Holds the ordered list of conversation turns, the student's level
    progression history, and the topics the student has explored.
    """
    session_id: str
    turns: list[ConversationTurn] = field(default_factory=list)
    level_history: list[dict] = field(default_factory=list)  # {from, to, timestamp}
    user_topics: list[str] = field(default_factory=list)

    def add_turn(self, role: str, content: str, level: str, topics: list[str] | None = None) -> ConversationTurn:
        turn = ConversationTurn(
            role=role,
            content=content,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            level=level,
            topics=topics or [],
        )
        self.turns.append(turn)
        return turn

    def record_level_change(self, from_level: str, to_level: str) -> None:
        self.level_history.append({
            "from": from_level,
            "to": to_level,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
