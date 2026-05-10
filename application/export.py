"""
application/export.py - Chat history export service.

Converts session state to a Markdown document for download.
"""

from __future__ import annotations

from datetime import datetime


def get_chat_history_markdown(session_state) -> str:
    """
    Export the chat history as a Markdown string.

    Args:
        session_state: Streamlit session_state (or any object with the same attributes).

    Returns:
        A Markdown-formatted string ready for download.
    """
    md = "# English Teacher AI - Historial de conversación\n\n"
    md += f"Sesión ID: {session_state.session_id}\n"
    md += f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    md += "Idioma objetivo: Inglés\n"
    md += f"Nivel CEFR actual: {session_state.selected_level}\n\n"

    if getattr(session_state, "level_history", []):
        md += "## Progresión de niveles\n\n"
        for change in session_state.level_history:
            md += f"- Cambió de {change['from']} a {change['to']} el {change['timestamp']}\n"
        md += "\n"

    md += "---\n\n"
    for msg in session_state.chat_history:
        ts = msg.get("timestamp", "")
        lvl = msg.get("level", "")
        if msg["role"] == "user":
            md += f"## Estudiante ({ts})\n\n{msg['content']}\n\n"
        else:
            md += f"## Tutor - {lvl} ({ts})\n\n{msg['content']}\n\n"
        md += "---\n\n"

    return md
