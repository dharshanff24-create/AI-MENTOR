"""Knowledge base management for loading, validating, and querying FAQs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class KnowledgeBaseManager:
    """Loads and serves FAQ entries from the JSON knowledge base."""

    def __init__(self, kb_path: str | Path | None = None) -> None:
        default_path = Path(__file__).resolve().parent / "faqs.json"
        self.kb_path = Path(kb_path) if kb_path else default_path
        self._metadata: dict[str, Any] = {}
        self._faqs: list[dict[str, Any]] = []
        self._faq_by_id: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        """Load and validate knowledge base entries from disk."""
        with self.kb_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        self._metadata = payload.get("metadata", {})
        raw_faqs = payload.get("faqs", [])
        if not isinstance(raw_faqs, list) or not raw_faqs:
            raise ValueError(f"Knowledge base at {self.kb_path} contains no FAQs.")

        required_fields = {"id", "topic", "question", "answer", "keywords"}
        self._faqs = []
        self._faq_by_id = {}
        for item in raw_faqs:
            missing = required_fields - set(item.keys())
            if missing:
                raise ValueError(
                    f"FAQ entry {item.get('id', '<unknown>')} missing fields: {sorted(missing)}"
                )
            self._faqs.append(item)
            self._faq_by_id[item["id"]] = item

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def get_all_faqs(self) -> list[dict[str, Any]]:
        """Return all FAQ entries."""
        return list(self._faqs)

    def get_faq_by_id(self, faq_id: str) -> dict[str, Any] | None:
        """Return a single FAQ entry by ID."""
        return self._faq_by_id.get(faq_id)

    def get_topics(self) -> list[str]:
        """Return unique ordered topic names."""
        configured = self._metadata.get("topics")
        if configured:
            return list(configured)
        seen: list[str] = []
        for faq in self._faqs:
            if faq["topic"] not in seen:
                seen.append(faq["topic"])
        return seen

    def get_faqs_by_topic(self, topic: str) -> list[dict[str, Any]]:
        """Return all FAQs belonging to a topic (case-insensitive)."""
        target = topic.strip().lower()
        return [faq for faq in self._faqs if faq["topic"].lower() == target]

    def get_suggested_questions(self, limit: int = 8) -> list[dict[str, str]]:
        """Return a curated set of diverse suggested questions across topics."""
        suggestions: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        # Pick the primary foundational FAQ from each topic first, then a second pass.
        for pass_idx in (0, 1):
            for topic in self.get_topics():
                topic_faqs = self.get_faqs_by_topic(topic)
                if pass_idx < len(topic_faqs):
                    faq = topic_faqs[pass_idx]
                    if faq["id"] not in seen_ids:
                        suggestions.append(
                            {
                                "id": faq["id"],
                                "topic": faq["topic"],
                                "question": faq["question"],
                            }
                        )
                        seen_ids.add(faq["id"])
                        if len(suggestions) >= limit:
                            return suggestions
        return suggestions

    def get_topic_summary(self) -> list[dict[str, Any]]:
        """Return topic names with FAQ counts and sample questions."""
        summary: list[dict[str, Any]] = []
        for topic in self.get_topics():
            items = self.get_faqs_by_topic(topic)
            summary.append(
                {
                    "topic": topic,
                    "count": len(items),
                    "sample_questions": [item["question"] for item in items[:4]],
                }
            )
        return summary
