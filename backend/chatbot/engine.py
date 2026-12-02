"""Main chatbot orchestrator combining KB, NLP pipeline, context, and analytics."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from analytics.logger import AnalyticsLogger
from knowledge_base.kb_manager import KnowledgeBaseManager
from nlp.intent_classifier import IntentClassifier
from nlp.preprocessor import NLPPreprocessor
from nlp.sentiment import SentimentAnalyzer
from nlp.similarity import SimilarityMatcher
from nlp.vectorizer import TfidfVectorizerWrapper

from .context_manager import ContextManager
from .response_generator import ResponseGenerator


class DoubtAssistantEngine:
    """End-to-end NLP chatbot engine for AI Doubt Clarification."""

    def __init__(
        self,
        kb_path: str | Path | None = None,
        conversations_path: str | Path | None = None,
        analytics_path: str | Path | None = None,
        confidence_threshold: float = 0.22,
    ) -> None:
        self.start_time = time.time()
        self.kb_manager = KnowledgeBaseManager(kb_path=kb_path)
        self.preprocessor = NLPPreprocessor()
        self.vectorizer = TfidfVectorizerWrapper(self.preprocessor)
        self.vectorizer.fit(self.kb_manager.get_all_faqs())

        self.similarity_matcher = SimilarityMatcher(
            self.vectorizer,
            confidence_threshold=confidence_threshold,
        )
        self.intent_classifier = IntentClassifier(self.preprocessor)
        self.sentiment_analyzer = SentimentAnalyzer()
        self.context_manager = ContextManager(storage_path=conversations_path)
        self.response_generator = ResponseGenerator()
        self.analytics_logger = AnalyticsLogger(storage_path=analytics_path)

    def process_message(
        self,
        message: str,
        session_id: str | None = None,
        preferred_language: str | None = None,
    ) -> dict[str, Any]:
        """Process a user query through the full NLP + context + analytics pipeline."""
        t0 = time.perf_counter()
        cleaned_message = (message or "").strip()
        if not cleaned_message:
            raise ValueError("Message cannot be empty.")

        session = self.context_manager.get_or_create_session(
            session_id=session_id,
            language=preferred_language or "en",
        )
        sid = session["session_id"]
        ctx = session.get("context", {})
        last_faq_id = ctx.get("last_faq_id")
        last_faq = self.kb_manager.get_faq_by_id(last_faq_id) if last_faq_id else None
        has_context = last_faq is not None

        detected_lang = self.preprocessor.detect_language(
            cleaned_message,
            preferred_language=preferred_language or session.get("language"),
        )
        sentiment = self.sentiment_analyzer.analyze(cleaned_message)
        intent = self.intent_classifier.classify(cleaned_message, has_context=has_context)

        # Save user message first in conversation history.
        self.context_manager.append_message(
            sid,
            role="user",
            content=cleaned_message,
            meta={
                "language": detected_lang,
                "sentiment": sentiment.label,
                "intent": intent.intent,
            },
        )

        nlp_debug: dict[str, Any] = {
            "tokens": [],
            "lemmatized_tokens": [],
            "cosine_score": 0.0,
            "matched_keywords": [],
        }

        if intent.intent in {"greeting", "farewell", "thanks", "help"}:
            result = self.response_generator.generate_conversational(
                intent=intent,
                language=detected_lang,
                suggested_questions=self.kb_manager.get_suggested_questions(limit=4),
            )
            self.context_manager.update_context(sid, language=detected_lang, increment_turn=True)
            answered = True
            matched_faq_id = None
        elif intent.intent in {"followup_repeat", "followup_example", "followup_more"} and last_faq is not None:
            related = self.kb_manager.get_faqs_by_topic(last_faq["topic"])
            result = self.response_generator.generate_followup(
                intent=intent,
                last_faq=last_faq,
                related_faqs=related,
                sentiment=sentiment,
                language=detected_lang,
            )
            self.context_manager.update_context(sid, language=detected_lang, increment_turn=True)
            answered = True
            matched_faq_id = last_faq["id"]
            nlp_debug = self.preprocessor.preprocess_with_details(cleaned_message)
            nlp_debug["cosine_score"] = result["confidence"]
        else:
            matches, nlp_details = self.similarity_matcher.match(
                cleaned_message,
                top_k=3,
            )
            best_match = matches[0] if matches else None
            was_enriched = False

            # Only enrich pronoun follow-ups (e.g., "What are its types?") if the standalone
            # query does not already strongly match an independent KB topic.
            if not best_match or best_match.confidence < 0.35:
                enriched_query, can_enrich = self.context_manager.enrich_query_with_context(
                    sid, cleaned_message
                )
                if can_enrich:
                    topic_hint = ctx.get("last_topic")
                    ctx_matches, ctx_details = self.similarity_matcher.match(
                        enriched_query,
                        top_k=3,
                        topic_hint=topic_hint,
                    )
                    if ctx_matches and (
                        not best_match or ctx_matches[0].confidence > best_match.confidence
                    ):
                        matches = ctx_matches
                        best_match = ctx_matches[0]
                        nlp_details = ctx_details
                        was_enriched = True
            nlp_debug = {
                "tokens": nlp_details.get("tokens", []),
                "filtered_tokens": nlp_details.get("filtered_tokens", []),
                "lemmatized_tokens": nlp_details.get("lemmatized_tokens", []),
                "cosine_score": best_match.cosine_score if best_match else 0.0,
                "matched_keywords": best_match.matched_keywords if best_match else [],
            }

            if best_match and self.similarity_matcher.is_confident_match(best_match):
                related = self.kb_manager.get_faqs_by_topic(best_match.faq["topic"])
                result = self.response_generator.generate_kb_answer(
                    match=best_match,
                    related_faqs=related,
                    sentiment=sentiment,
                    intent=intent,
                    language=detected_lang,
                    is_followup=was_enriched,
                )
                self.context_manager.update_context(
                    sid,
                    language=detected_lang,
                    faq_id=best_match.faq["id"],
                    topic=best_match.faq["topic"],
                    question=best_match.faq["question"],
                    increment_turn=True,
                )
                answered = True
                matched_faq_id = best_match.faq["id"]
            else:
                best_conf = best_match.confidence if best_match else 0.0
                result = self.response_generator.generate_fallback(
                    query=cleaned_message,
                    best_confidence=best_conf,
                    suggested_questions=self.kb_manager.get_suggested_questions(limit=4),
                    sentiment=sentiment,
                    language=detected_lang,
                )
                self.context_manager.update_context(sid, language=detected_lang, increment_turn=True)
                answered = False
                matched_faq_id = None

        assistant_meta = {
            "topic": result["topic"],
            "confidence": result["confidence"],
            "intent": intent.intent,
            "sentiment": sentiment.label,
            "sentiment_score": sentiment.score,
            "language": detected_lang,
            "matched_question": result.get("matched_question"),
            "example": result.get("example"),
            "is_fallback": result.get("is_fallback", False),
            "is_followup": result.get("is_followup", False),
            "suggestions": result.get("suggestions", []),
            "nlp_debug": nlp_debug,
        }

        assistant_msg = self.context_manager.append_message(
            sid,
            role="assistant",
            content=result["reply"],
            meta=assistant_meta,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        self.analytics_logger.log_query(
            session_id=sid,
            user_query=cleaned_message,
            language=detected_lang,
            intent=intent.intent,
            sentiment=sentiment.label,
            matched_topic=result["topic"],
            matched_faq_id=matched_faq_id,
            confidence=result["confidence"],
            answered=answered,
            is_followup=result.get("is_followup", False),
            response_time_ms=elapsed_ms,
        )

        return {
            "session_id": sid,
            "message_id": assistant_msg["id"],
            "timestamp": assistant_msg["timestamp"],
            "reply": result["reply"],
            "response_time_ms": elapsed_ms,
            **assistant_meta,
        }

    def get_health(self) -> dict[str, Any]:
        """Return health status and NLP runtime readiness."""
        return {
            "status": "healthy",
            "service": "AI Doubt Clarification Assistant",
            "task_id": "AI-LT-006",
            "student_code": "DAS015035",
            "student_name": "Dharshan M",
            "uptime_seconds": round(time.time() - self.start_time, 1),
            "knowledge_base": {
                "total_faqs": len(self.kb_manager.get_all_faqs()),
                "topics": self.kb_manager.get_topics(),
                "vocabulary_size": self.vectorizer.vocabulary_size,
            },
            "nlp_capabilities": self.preprocessor.capabilities,
        }
