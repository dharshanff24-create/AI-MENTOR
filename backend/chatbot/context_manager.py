"""Conversation context and session persistence manager (JSON-backed)."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ContextManager:
    """Manages multi-turn conversation history and follow-up context per session."""

    def __init__(self, storage_path: str | Path | None = None) -> None:
        default_path = Path(__file__).resolve().parent.parent / "data" / "conversations.json"
        self.storage_path = Path(storage_path) if storage_path else default_path
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            self._sessions = {}
            self._save()
            return
        try:
            with self.storage_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("sessions"), dict):
                self._sessions = data["sessions"]
            else:
                self._sessions = {}
        except (json.JSONDecodeError, OSError):
            self._sessions = {}

    def _save(self) -> None:
        payload = {"sessions": self._sessions, "updated_at": _utc_now_iso()}
        with self.storage_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    def create_session(self, session_id: str | None = None, language: str = "en") -> dict[str, Any]:
        """Create and persist a new conversation session."""
        sid = session_id or f"chat-{uuid.uuid4().hex[:10]}"
        now = _utc_now_iso()
        session = {
            "session_id": sid,
            "title": "New Doubt Session",
            "created_at": now,
            "updated_at": now,
            "language": language,
            "context": {
                "last_faq_id": None,
                "last_topic": None,
                "last_question": None,
                "turn_count": 0,
            },
            "messages": [],
        }
        self._sessions[sid] = session
        self._save()
        return session

    def get_or_create_session(self, session_id: str | None = None, language: str = "en") -> dict[str, Any]:
        """Return an existing session or initialize a new one."""
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        return self.create_session(session_id=session_id, language=language)

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        return self._sessions.get(session_id)

    def list_sessions(self) -> list[dict[str, Any]]:
        """Return lightweight session summaries sorted by most recently updated."""
        summaries: list[dict[str, Any]] = []
        for sid, sess in self._sessions.items():
            messages = sess.get("messages", [])
            last_preview = messages[-1]["content"][:80] if messages else ""
            summaries.append(
                {
                    "session_id": sid,
                    "title": sess.get("title", "New Doubt Session"),
                    "created_at": sess.get("created_at"),
                    "updated_at": sess.get("updated_at"),
                    "message_count": len(messages),
                    "last_topic": sess.get("context", {}).get("last_topic"),
                    "last_preview": last_preview,
                }
            )
        summaries.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
        return summaries

    def count_sessions(self) -> int:
        return len(self._sessions)

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a user or assistant message and update session metadata."""
        session = self.get_or_create_session(session_id)
        now = _utc_now_iso()
        msg = {
            "id": f"msg-{uuid.uuid4().hex[:10]}",
            "role": role,
            "content": content,
            "timestamp": now,
            "meta": meta or {},
        }
        session["messages"].append(msg)
        session["updated_at"] = now

        # Auto-title session from the first substantive user prompt.
        if role == "user" and session.get("title") == "New Doubt Session":
            clean_title = content.strip().replace("\n", " ")
            session["title"] = (clean_title[:42] + "...") if len(clean_title) > 42 else clean_title

        self._save()
        return msg

    def update_context(
        self,
        session_id: str,
        *,
        language: str | None = None,
        faq_id: str | None = None,
        topic: str | None = None,
        question: str | None = None,
        increment_turn: bool = True,
    ) -> None:
        """Update conversational context after processing a turn."""
        session = self.get_or_create_session(session_id)
        if language:
            session["language"] = language
        ctx = session.setdefault("context", {})
        if faq_id is not None:
            ctx["last_faq_id"] = faq_id
        if topic is not None:
            ctx["last_topic"] = topic
        if question is not None:
            ctx["last_question"] = question
        if increment_turn:
            ctx["turn_count"] = int(ctx.get("turn_count", 0)) + 1
        session["updated_at"] = _utc_now_iso()
        self._save()

    def enrich_query_with_context(self, session_id: str, query: str) -> tuple[str, bool]:
        """Expand pronoun-based follow-up queries using the previous topic/question."""
        session = self._sessions.get(session_id)
        if not session:
            return query, False

        ctx = session.get("context", {})
        last_question = ctx.get("last_question")
        last_topic = ctx.get("last_topic")
        if not last_question and not last_topic:
            return query, False

        lowered = query.lower().strip()
        pronoun_followup = bool(
            re.search(r"\b(it|its|that|this|they|them|those)\b", lowered)
            and len(lowered.split()) <= 8
        )
        if pronoun_followup:
            anchor = last_question or last_topic or ""
            return f"{query} {anchor}".strip(), True

        return query, False

    def clear_session(self, session_id: str) -> bool:
        """Delete a single conversation session."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            self._save()
            return True
        return False

    def clear_all_sessions(self) -> int:
        """Delete all conversation sessions and return count cleared."""
        count = len(self._sessions)
        self._sessions = {}
        self._save()
        return count
