"""JSON-backed analytics and query tracking module."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AnalyticsLogger:
    """Persists query history and computes Admin Dashboard metrics."""

    def __init__(self, storage_path: str | Path | None = None) -> None:
        default_path = Path(__file__).resolve().parent.parent / "data" / "analytics_logs.json"
        self.storage_path = Path(storage_path) if storage_path else default_path
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._logs: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            self._logs = []
            self._save()
            return
        try:
            with self.storage_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if isinstance(payload, dict) and isinstance(payload.get("logs"), list):
                self._logs = payload["logs"]
            else:
                self._logs = []
        except (json.JSONDecodeError, OSError):
            self._logs = []

    def _save(self) -> None:
        payload = {"logs": self._logs}
        with self.storage_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    def log_query(
        self,
        *,
        session_id: str,
        user_query: str,
        language: str,
        intent: str,
        sentiment: str,
        matched_topic: str,
        matched_faq_id: str | None,
        confidence: float,
        answered: bool,
        is_followup: bool,
        response_time_ms: float,
    ) -> dict[str, Any]:
        """Append a structured query log record."""
        entry = {
            "id": f"log-{uuid.uuid4().hex[:10]}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "user_query": user_query,
            "language": language,
            "intent": intent,
            "sentiment": sentiment,
            "matched_topic": matched_topic,
            "matched_faq_id": matched_faq_id,
            "confidence": round(float(confidence), 4),
            "answered": bool(answered),
            "is_followup": bool(is_followup),
            "response_time_ms": round(float(response_time_ms), 2),
        }
        self._logs.append(entry)
        self._save()
        return entry

    def get_summary(self, total_conversations: int = 0) -> dict[str, Any]:
        """Aggregate dashboard metrics from stored logs."""
        total_queries = len(self._logs)
        if total_queries == 0:
            return {
                "total_queries": 0,
                "total_conversations": total_conversations,
                "successful_answers": 0,
                "success_rate": 0.0,
                "average_confidence": 0.0,
                "average_response_ms": 0.0,
                "unknown_questions_count": 0,
                "unknown_questions": [],
                "top_topics": [],
                "sentiment_breakdown": {"positive": 0, "neutral": 0, "negative": 0},
                "language_breakdown": {"en": 0, "ta": 0, "hi": 0},
                "recent_activity": [],
            }

        answered_count = sum(1 for item in self._logs if item.get("answered"))
        success_rate = round((answered_count / total_queries) * 100, 1)
        avg_confidence = round(
            sum(float(item.get("confidence", 0.0)) for item in self._logs) / total_queries,
            4,
        )
        avg_response_ms = round(
            sum(float(item.get("response_time_ms", 0.0)) for item in self._logs) / total_queries,
            2,
        )

        topic_counts: Counter[str] = Counter()
        sentiment_counts: Counter[str] = Counter({"positive": 0, "neutral": 0, "negative": 0})
        language_counts: Counter[str] = Counter({"en": 0, "ta": 0, "hi": 0})
        unknown_questions: list[dict[str, Any]] = []

        for item in self._logs:
            topic = item.get("matched_topic") or "Unknown"
            if item.get("answered") and topic not in {"Unknown", "General Assistant"}:
                topic_counts[topic] += 1
            sentiment_counts[item.get("sentiment", "neutral")] += 1
            language_counts[item.get("language", "en")] += 1
            if not item.get("answered"):
                unknown_questions.append(
                    {
                        "id": item["id"],
                        "query": item["user_query"],
                        "confidence": item["confidence"],
                        "language": item["language"],
                        "timestamp": item["timestamp"],
                    }
                )

        top_topics = [
            {"topic": topic, "count": count}
            for topic, count in topic_counts.most_common(7)
        ]

        # Count unique sessions seen if active conversations were cleared or lower.
        unique_sessions = len({item.get("session_id") for item in self._logs if item.get("session_id")})

        return {
            "total_queries": total_queries,
            "total_conversations": max(total_conversations, unique_sessions),
            "successful_answers": answered_count,
            "success_rate": success_rate,
            "average_confidence": avg_confidence,
            "average_response_ms": avg_response_ms,
            "unknown_questions_count": len(unknown_questions),
            "unknown_questions": list(reversed(unknown_questions[-10:])),
            "top_topics": top_topics,
            "sentiment_breakdown": dict(sentiment_counts),
            "language_breakdown": dict(language_counts),
            "recent_activity": list(reversed(self._logs[-15:])),
        }

    def clear_logs(self) -> int:
        """Clear analytics logs (utility for testing/reset)."""
        count = len(self._logs)
        self._logs = []
        self._save()
        return count
