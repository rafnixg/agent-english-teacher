"""
infrastructure/workspace_store.py — Persistent workspace management.

Workspaces group a conversation session, its RAG document index and settings.
Data is stored as JSON files under ./workspaces/:

    workspaces/
        index.json          ← registry of all workspaces
        {workspace_id}.json ← session data per workspace

Special workspace:
    • "default" — always exists, cannot be deleted or renamed.

Methodology PDFs are global (methodology-library ChromaDB collection) and
are NOT tied to any workspace.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from infrastructure.logger import get_logger

_log = get_logger(__name__)

_WORKSPACES_DIR = Path("./workspaces")
_INDEX_FILE = _WORKSPACES_DIR / "index.json"

DEFAULT_WORKSPACE_ID = "default"
DEFAULT_WORKSPACE_NAME = "Default"

# Keys that are JSON-serializable and should survive across sessions.
# "messages" is intentionally omitted — rebuilt from chat_history on load.
# "uploaded_file" is intentionally omitted — contains raw bytes (not JSON-safe).
# "current_level_changed" is intentionally omitted — transient flag, reset on load.
_PERSISTABLE_KEYS: tuple[str, ...] = (
    "chat_history",
    "chat_started",
    "greeting_added",
    "selected_level",
    "level_history",
    "user_topics",
    "rag_last_context",
    "llm_call_count",
    "llm_total_time_ms",
    "llm_last_duration_ms",
    "llm_min_duration_ms",
    "llm_max_duration_ms",
    "llm_total_input_tokens_est",
    "llm_total_output_tokens_est",
    "llm_total_cost_usd",
    "llm_calls_by_level",
    "llm_model_name",
    "llm_errors",
    "rag_retrieval_count",
    "rag_hit_count",
    "rag_distance_sum",
    "rag_distance_n",
    "processed_files",
)

# Full set of session-state defaults for a fresh workspace
WORKSPACE_DEFAULTS: dict = {
    "messages": [],
    "chat_history": [],
    "chat_started": False,
    "greeting_added": False,
    "uploaded_file": None,
    "selected_level": "B1 (Intermedio)",
    "level_history": [],
    "user_topics": [],
    "current_level_changed": False,
    "rag_last_context": {"turns": [], "doc_chunks": [], "has_context": False},
    "llm_call_count": 0,
    "llm_total_time_ms": 0.0,
    "llm_last_duration_ms": 0.0,
    "llm_min_duration_ms": None,
    "llm_max_duration_ms": 0.0,
    "llm_total_input_tokens_est": 0,
    "llm_total_output_tokens_est": 0,
    "llm_total_cost_usd": 0.0,
    "llm_calls_by_level": {},
    "llm_model_name": "",
    "llm_errors": 0,
    "rag_retrieval_count": 0,
    "rag_hit_count": 0,
    "rag_distance_sum": 0.0,
    "rag_distance_n": 0,
    "processed_files": {},
}


class WorkspaceStore:
    """JSON-file-backed workspace registry.

    Usage:
        store = WorkspaceStore()
        ws = store.create_workspace("Grammar Focus")
        data = store.load_workspace(ws["id"])
        store.save_workspace(ws["id"], st.session_state)
    """

    def __init__(self, base_dir: Path = _WORKSPACES_DIR) -> None:
        self._dir = Path(base_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._ensure_default()

    # ── Index management ──────────────────────────────────────

    def list_workspaces(self) -> list[dict]:
        """Return list of workspace metadata dicts, ordered as stored."""
        if not _INDEX_FILE.exists():
            return []
        try:
            return json.loads(_INDEX_FILE.read_text(encoding="utf-8"))
        except Exception as exc:
            _log.warning("Failed to read workspace index: %s", exc)
            return []

    def _save_index(self, workspaces: list[dict]) -> None:
        _INDEX_FILE.write_text(
            json.dumps(workspaces, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _ensure_default(self) -> None:
        ws_list = self.list_workspaces()
        if not any(w["id"] == DEFAULT_WORKSPACE_ID for w in ws_list):
            ws_list.insert(0, {
                "id": DEFAULT_WORKSPACE_ID,
                "name": DEFAULT_WORKSPACE_NAME,
                "created_at": datetime.now().isoformat(),
                "last_active": datetime.now().isoformat(),
            })
            self._save_index(ws_list)
            _log.info("Default workspace created")

    # ── CRUD ──────────────────────────────────────────────────

    def create_workspace(self, name: str) -> dict:
        """Create a new workspace and return its metadata dict."""
        ws = {
            "id": uuid.uuid4().hex[:12],
            "name": name.strip() or "Workspace",
            "created_at": datetime.now().isoformat(),
            "last_active": datetime.now().isoformat(),
        }
        ws_list = self.list_workspaces()
        ws_list.append(ws)
        self._save_index(ws_list)
        _log.info("Workspace created | id=%s name=%s", ws["id"], ws["name"])
        return ws

    def rename_workspace(self, workspace_id: str, new_name: str) -> bool:
        """Rename a workspace (including default). Returns True on success."""
        ws_list = self.list_workspaces()
        for w in ws_list:
            if w["id"] == workspace_id:
                w["name"] = new_name.strip() or w["name"]
                self._save_index(ws_list)
                _log.info("Workspace renamed | id=%s new_name=%s", workspace_id, w["name"])
                return True
        return False

    def delete_workspace(self, workspace_id: str) -> bool:
        """Delete a workspace and its saved session data. Cannot delete 'default'."""
        if workspace_id == DEFAULT_WORKSPACE_ID:
            _log.warning("Attempted to delete the default workspace — ignored")
            return False
        ws_list = [w for w in self.list_workspaces() if w["id"] != workspace_id]
        self._save_index(ws_list)
        data_file = self._dir / f"{workspace_id}.json"
        if data_file.exists():
            data_file.unlink()
        _log.info("Workspace deleted | id=%s", workspace_id)
        return True

    def get_workspace_meta(self, workspace_id: str) -> dict | None:
        """Return the metadata dict for one workspace (from index), or None."""
        return next(
            (w for w in self.list_workspaces() if w["id"] == workspace_id),
            None,
        )

    def update_last_active(self, workspace_id: str) -> None:
        ws_list = self.list_workspaces()
        for w in ws_list:
            if w["id"] == workspace_id:
                w["last_active"] = datetime.now().isoformat()
                break
        self._save_index(ws_list)

    # ── Session data ──────────────────────────────────────────

    def load_workspace(self, workspace_id: str) -> dict:
        """
        Load session data for a workspace.

        - Returns defaults for a brand-new workspace.
        - Rebuilds `messages` from `chat_history` (avoids persisting duplicate data).
        - Fills missing keys with defaults (forward-compatible with new keys).
        """
        data_file = self._dir / f"{workspace_id}.json"
        result: dict = dict(WORKSPACE_DEFAULTS)

        if data_file.exists():
            try:
                saved = json.loads(data_file.read_text(encoding="utf-8"))
                result.update(saved)
            except Exception as exc:
                _log.warning("Failed to load workspace %s: %s", workspace_id, exc)

        # Rebuild messages from chat_history (messages is not persisted directly)
        result["messages"] = [
            {"role": m["role"], "content": m["content"]}
            for m in result.get("chat_history", [])
        ]

        # Transient flags always start clean on load
        result["current_level_changed"] = False
        result["uploaded_file"] = None

        return result

    def save_workspace(self, workspace_id: str, session_state) -> None:
        """Persist the relevant session_state keys for a workspace to disk."""
        data: dict = {}
        for key in _PERSISTABLE_KEYS:
            val = session_state.get(key, WORKSPACE_DEFAULTS.get(key))
            data[key] = val

        data_file = self._dir / f"{workspace_id}.json"
        try:
            data_file.write_text(
                json.dumps(data, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
        except Exception as exc:
            _log.error("Failed to save workspace %s: %s", workspace_id, exc)
            return

        self.update_last_active(workspace_id)
        _log.debug("Workspace saved | id=%s", workspace_id)
